"""
sensitivity_tools.py
--------------------
Global sensitivity analysis utilities, primarily wrapping **PyApprox**.

Two routes to Sobol main (S1) and total (ST) indices are exposed:

    1. ``pce_sobol_indices(surrogate)``
       For a PCE surrogate fitted by ``fit_pce_surrogate(...)``, this
       calls PyApprox 2.0's
       ``sensitivity.variance_based.pce.main_effect_sobol_indices`` and
       ``total_sobol_indices`` on the fitted PCE object. The result is
       analytic (no Monte-Carlo noise) and computed in milliseconds.

       If PyApprox is unavailable and the surrogate was fitted by the
       fallback Legendre PCE, the function computes the indices from
       coefficients via the same closed-form identity (orthonormal
       basis ⇒ Sobol indices are coefficient sums).

    2. ``mc_sobol_indices(predict_fn, bounds, n_base, seed)``
       Saltelli/Jansen Monte-Carlo estimator usable with any callable
       (a GP surrogate, the true expensive model, the toy function).
       Used in the optional "ground-truth" check and the GP comparison.

The output of both routines is the same dict shape::

    {"names": [...], "S1": np.ndarray, "ST": np.ndarray}

A small ``sobol_dataframe`` helper turns it into a tidy pandas DataFrame.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from .surrogate_tools import Surrogate, pyapprox_available


# ---------------------------------------------------------------------------
# PCE Sobol indices
# ---------------------------------------------------------------------------
def _pce_sobol_from_coefs_indices(coefs: np.ndarray, indices: np.ndarray):
    """
    Analytic Sobol indices for a PCE in an *orthonormal* basis.

    Parameters
    ----------
    coefs : array of shape (n_basis, n_qoi) or (n_basis,)
        PCE coefficients (PyApprox convention).
    indices : array of shape (d, n_basis)
        Multi-index set (PyApprox convention: variables on rows).

    Returns
    -------
    S1, ST : arrays of shape (d,)
    """
    coefs = np.asarray(coefs)
    if coefs.ndim == 2:
        coefs = coefs[:, 0]
    d, n_basis = indices.shape

    nonconst_mask = np.any(indices > 0, axis=0)
    c2 = coefs[nonconst_mask] ** 2
    idx = indices[:, nonconst_mask]            # (d, n_basis_nc)
    total_var = float(c2.sum())

    if total_var <= 0:
        return np.zeros(d), np.zeros(d)

    active = idx > 0                            # (d, n_basis_nc) bool
    n_active = active.sum(axis=0)               # how many vars each term involves
    S1 = np.zeros(d)
    ST = np.zeros(d)
    for i in range(d):
        only_i = active[i] & (n_active == 1)
        involves_i = active[i]
        S1[i] = c2[only_i].sum() / total_var
        ST[i] = c2[involves_i].sum() / total_var
    return np.clip(S1, 0.0, 1.0), np.clip(ST, 0.0, 1.0)


def pce_sobol_indices(
    surrogate: Surrogate, names: Optional[Iterable[str]] = None
) -> dict:
    """
    Compute analytic Sobol main (S1) and total (ST) indices from a PCE
    surrogate. Uses PyApprox's helper when available, an equivalent
    closed-form computation otherwise.

    Parameters
    ----------
    surrogate : Surrogate
        Must have ``kind == 'pce'``.
    names : iterable of str or None
        Optional parameter names for the returned dict.
    """
    if surrogate.kind != "pce":
        raise ValueError("pce_sobol_indices requires a PCE surrogate.")

    engine = surrogate.extra.get("engine", "")

    if engine == "pyapprox" and pyapprox_available():
        # PyApprox 2.0: main / total Sobol indices read directly off the
        # fitted PCE object (analytic, from the orthonormal coefficients).
        from pyapprox.sensitivity.variance_based.pce import (
            main_effect_sobol_indices,
            total_sobol_indices,
        )
        pce = surrogate.extra["pce"]
        S1 = np.asarray(main_effect_sobol_indices(pce)).ravel()
        ST = np.asarray(total_sobol_indices(pce)).ravel()
    else:
        # Fallback Legendre PCE: closed-form indices from coefficient sums.
        coefs = surrogate.extra["coefficients"]
        indices = surrogate.extra["indices"]
        S1, ST = _pce_sobol_from_coefs_indices(coefs, indices)

    d = len(surrogate.bounds[0])
    if names is None:
        names = surrogate.param_names or [f"x{i+1}" for i in range(d)]
    return {
        "names": list(names),
        "S1": np.clip(S1, 0.0, 1.0),
        "ST": np.clip(ST, 0.0, 1.0),
    }


# ---------------------------------------------------------------------------
# Monte-Carlo Saltelli estimator for arbitrary callables
# ---------------------------------------------------------------------------
def mc_sobol_indices(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    bounds: Tuple[np.ndarray, np.ndarray],
    names: Optional[Iterable[str]] = None,
    n_base: int = 5000,
    seed: int = 0,
) -> dict:
    """
    Estimate Sobol main and total indices by the Jansen / Saltelli
    pick-and-freeze estimator. Suitable for GP surrogates, the toy
    function, or the true expensive model.

    Cost: ``n_base * (d + 2)`` function evaluations.
    """
    lo = np.asarray(bounds[0], dtype=float)
    hi = np.asarray(bounds[1], dtype=float)
    d = len(lo)
    rng = np.random.default_rng(seed)

    A = lo + rng.uniform(0, 1, size=(n_base, d)) * (hi - lo)
    B = lo + rng.uniform(0, 1, size=(n_base, d)) * (hi - lo)
    yA = predict_fn(A).ravel()
    yB = predict_fn(B).ravel()
    var_y = float(np.var(np.concatenate([yA, yB])))
    if var_y <= 0:
        return {
            "names": list(names) if names is not None else [f"x{i+1}" for i in range(d)],
            "S1": np.zeros(d),
            "ST": np.zeros(d),
        }

    S1 = np.zeros(d)
    ST = np.zeros(d)
    for i in range(d):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        yAB_i = predict_fn(AB_i).ravel()
        S1[i] = float(np.mean(yB * (yAB_i - yA)) / var_y)
        ST[i] = float(0.5 * np.mean((yA - yAB_i) ** 2) / var_y)

    if names is None:
        names = [f"x{i+1}" for i in range(d)]
    return {
        "names": list(names),
        "S1": np.clip(S1, 0.0, 1.0),
        "ST": np.clip(ST, 0.0, 1.0),
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals on Sobol indices
# ---------------------------------------------------------------------------
def bootstrap_sobol(
    X: np.ndarray,
    y: np.ndarray,
    degree: int = 3,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    names: Optional[Iterable[str]] = None,
    n_boot: int = 40,
    seed: int = 0,
) -> "pd.DataFrame":
    """Resample the training runs, refit the PCE, and collect the spread of
    total-order Sobol indices.

    This turns a single bar chart into one with **error bars** — the honest way
    to show how confident we are in a ranking given only a few model runs.
    Returns a tidy DataFrame (one row per parameter) sorted by mean ST.
    """
    from .surrogate_tools import fit_pce_surrogate

    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    n, d = X.shape
    rng = np.random.default_rng(seed)

    ST = np.empty((n_boot, d))
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)            # resample with replacement
        s = fit_pce_surrogate(X[idx], y[idx], degree=degree,
                              bounds=bounds, param_names=list(names) if names else None)
        ST[b] = pce_sobol_indices(s)["ST"]

    if names is None:
        names = [f"x{i+1}" for i in range(d)]
    df = pd.DataFrame({
        "parameter": list(names),
        "ST_mean": ST.mean(axis=0),
        "ST_lo": np.percentile(ST, 5, axis=0),
        "ST_hi": np.percentile(ST, 95, axis=0),
    })
    return df.sort_values("ST_mean", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tidy DataFrame
# ---------------------------------------------------------------------------
def sobol_dataframe(indices: dict) -> pd.DataFrame:
    """Turn a Sobol index dict into a tidy DataFrame sorted by ST descending."""
    df = pd.DataFrame(
        {"parameter": indices["names"], "S1": indices["S1"], "ST": indices["ST"]}
    )
    df["interaction"] = (df["ST"] - df["S1"]).clip(lower=0.0)
    return df.sort_values("ST", ascending=False).reset_index(drop=True)
