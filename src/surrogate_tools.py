"""
surrogate_tools.py
------------------
Surrogate-modelling wrappers around **PyApprox** (the primary engine
for this workshop). They hide two awkward bits of PyApprox so the
notebook stays clean:

    * PyApprox uses *column-major* samples ``(d, n)`` while the rest of
      the scientific-Python ecosystem uses ``(n, d)``. We accept the
      sklearn convention everywhere and transpose internally.
    * Input variables in PyApprox are described by ``scipy.stats``
      marginals. We build them from a simple ``(lower, upper)`` pair.

Two surrogate types are exposed:

    fit_pce_surrogate(X, y, degree, bounds=None)
        Polynomial Chaos Expansion via PyApprox 2.0's object API
        (``create_pce`` + ``pce.fit``) with a total-degree basis. Sobol
        indices for this surrogate come from the PCE coefficients in closed
        form (see ``sensitivity_tools.py``).

    fit_gp_surrogate(X, y)
        Gaussian-process regression via scikit-learn (PyApprox has a GP
        too but its API is heavier — we use sklearn here so the workshop
        contrasts cleanly with the PCE narrative).

The PCE wrapper falls back to a pure-numpy orthonormal-Legendre
implementation **only** if PyApprox cannot be imported. When that
happens the wrapper raises a visible warning so participants know they
are in a degraded mode.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from numpy.polynomial.legendre import legval


# ---------------------------------------------------------------------------
# Try to import PyApprox; record the result for a visible warning later.
# ---------------------------------------------------------------------------
try:
    # PyApprox 2.0 API (pyapprox 1.x is not installable on Python 3.12 /
    # current Colab, so the workshop targets 2.0).
    from pyapprox.util.backends.numpy import NumpyBkd as _NumpyBkd
    from pyapprox.probability import UniformMarginal as _UniformMarginal
    from pyapprox.surrogates.affine.univariate.factory import (
        create_basis_1d as _create_basis_1d,
    )
    from pyapprox.surrogates.affine import (
        create_pce as _create_pce,
        OMPSolver as _OMPSolver,
    )
    _PYAPPROX_AVAILABLE = True
    _PYAPPROX_ERROR: Optional[str] = None
except Exception as e:  # pragma: no cover
    _PYAPPROX_AVAILABLE = False
    _PYAPPROX_ERROR = repr(e)


def pyapprox_available() -> bool:
    """True if the real PyApprox is importable in this environment."""
    return _PYAPPROX_AVAILABLE


# ---------------------------------------------------------------------------
# Surrogate container
# ---------------------------------------------------------------------------
@dataclass
class Surrogate:
    """Lightweight handle around a fitted surrogate model."""
    kind: str                       # "pce" or "gp"
    predict_fn: Callable            # (n, d) -> (n,)
    bounds: Tuple[np.ndarray, np.ndarray]
    param_names: Optional[list] = None
    extra: Optional[dict] = None    # surrogate-specific bits

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.predict_fn(X)


# ---------------------------------------------------------------------------
# Bound utilities
# ---------------------------------------------------------------------------
def _bounds_or_inferred(
    X: np.ndarray, bounds: Optional[Tuple[np.ndarray, np.ndarray]]
) -> Tuple[np.ndarray, np.ndarray]:
    if bounds is None:
        return X.min(axis=0), X.max(axis=0)
    lo, hi = bounds
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def _build_pyapprox_bases(lo: np.ndarray, hi: np.ndarray):
    """Build PyApprox 1D orthonormal bases for independent uniforms on [lo, hi].

    Returns ``(bases_1d, bkd)`` ready for ``create_pce``. In PyApprox 2.0 the
    input distribution is described by per-dimension marginals; uniform
    marginals here give a Legendre orthonormal basis on each axis.
    """
    bkd = _NumpyBkd()
    marginals = [
        _UniformMarginal(float(lo[i]), float(hi[i]), bkd) for i in range(len(lo))
    ]
    bases_1d = [_create_basis_1d(m, bkd) for m in marginals]
    return bases_1d, bkd


# ===========================================================================
# Primary PCE path — PyApprox
# ===========================================================================
def _fit_pce_pyapprox(
    X: np.ndarray,
    y: np.ndarray,
    degree: int,
    lo: np.ndarray,
    hi: np.ndarray,
    param_names: Optional[list],
    max_nonzeros: int = 60,
) -> Surrogate:
    """Fit a PCE via PyApprox and wrap the result in a ``Surrogate``.

    Uses the PyApprox 2.0 object API: build per-dimension bases, create a
    total-degree candidate basis (``pnorm=1.0``), and fit it with a *sparse*
    Orthogonal Matching Pursuit solver. Sparsity is the whole point of the
    "limited model runs" story: with few training points the full total-degree
    basis is under-determined (e.g. 560 terms vs 450 runs for Sacramento), so
    OMP greedily keeps only the most informative terms — including the key
    two-way interactions — and stays well-determined. The term budget is capped
    below both the basis size and the sample count so this holds at any training
    size (the stability scan relies on that).

    PyApprox keeps the ``(d, n)`` sample convention; we transpose the ``(n, d)``
    workshop arrays here and nowhere else. The values array must be 1-D ``(n,)``
    (or ``(n_qoi, n)``) — a ``(n, 1)`` column vector is rejected by 2.0.
    """
    bases_1d, bkd = _build_pyapprox_bases(lo, hi)
    pce = _create_pce(bases_1d, degree, bkd, pnorm=1.0, nqoi=1)

    n_terms = int(pce.nterms())
    budget = int(min(max_nonzeros, n_terms, max(1, X.shape[0] - 1)))
    solver = _OMPSolver(bkd, max_nonzeros=budget, rtol=1e-8)
    pce.fit(X.T, y, solver=solver)            # samples (d, n), values (n,)

    def _predict(X_new: np.ndarray) -> np.ndarray:
        return np.asarray(pce(X_new.T)).ravel()

    return Surrogate(
        kind="pce",
        predict_fn=_predict,
        bounds=(lo, hi),
        param_names=param_names,
        extra={
            "engine": "pyapprox",
            "pce": pce,                       # Sobol read straight off this in 2.0
            "coefficients": np.asarray(pce.get_coefficients()),
            "degree": degree,
            "n_basis": int(pce.nterms()),
        },
    )


# ===========================================================================
# Fallback PCE — orthonormal Legendre (used only if PyApprox missing)
# ===========================================================================
def _total_degree_multi_indices(d: int, p: int) -> np.ndarray:
    """All multi-indices alpha of length d with sum(alpha) <= p (efficient)."""
    out: list = []

    def _recurse(current: list, remaining: int) -> None:
        if len(current) == d:
            out.append(tuple(current))
            return
        if len(current) == d - 1:
            for k in range(remaining + 1):
                out.append(tuple(current + [k]))
            return
        for k in range(remaining + 1):
            _recurse(current + [k], remaining - k)

    _recurse([], p)
    return np.array(out, dtype=int)


def _legendre_orthonormal(n: int, x: np.ndarray) -> np.ndarray:
    coef = np.zeros(n + 1)
    coef[n] = 1.0
    return np.sqrt(2.0 * n + 1.0) * legval(x, coef)


def _design_matrix(X_unit: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    n_samples, d = X_unit.shape
    max_deg = int(alphas.max())
    univariate = np.empty((d, max_deg + 1, n_samples))
    for j in range(d):
        for n in range(max_deg + 1):
            univariate[j, n] = _legendre_orthonormal(n, X_unit[:, j])
    Phi = np.ones((n_samples, alphas.shape[0]))
    for k, alpha in enumerate(alphas):
        for j in range(d):
            Phi[:, k] *= univariate[j, alpha[j]]
    return Phi


def _fit_pce_fallback(
    X: np.ndarray,
    y: np.ndarray,
    degree: int,
    lo: np.ndarray,
    hi: np.ndarray,
    param_names: Optional[list],
    ridge: float = 1e-10,
) -> Surrogate:
    """Pure-numpy orthonormal-Legendre PCE. Only used if PyApprox is absent."""
    X_unit = 2.0 * (X - lo) / (hi - lo + 1e-12) - 1.0
    alphas = _total_degree_multi_indices(X.shape[1], degree)
    Phi = _design_matrix(X_unit, alphas)
    A = Phi.T @ Phi + ridge * np.eye(Phi.shape[1])
    coefs = np.linalg.solve(A, Phi.T @ y)

    def _predict(X_new: np.ndarray) -> np.ndarray:
        Xn = 2.0 * (X_new - lo) / (hi - lo + 1e-12) - 1.0
        return _design_matrix(Xn, alphas) @ coefs

    return Surrogate(
        kind="pce",
        predict_fn=_predict,
        bounds=(lo, hi),
        param_names=param_names,
        extra={
            "engine": "fallback_legendre",
            "coefficients": coefs.reshape(-1, 1),
            "indices": alphas.T,         # match PyApprox convention: (d, n_basis)
            "degree": degree,
            "n_basis": len(coefs),
        },
    )


# ===========================================================================
# Public PCE constructor
# ===========================================================================
def fit_pce_surrogate(
    X: np.ndarray,
    y: np.ndarray,
    degree: int = 3,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    param_names: Optional[list] = None,
    max_nonzeros: int = 60,
) -> Surrogate:
    """
    Fit a Polynomial Chaos Expansion surrogate (PyApprox primary).

    Parameters
    ----------
    X : array (n_samples, d)
    y : array (n_samples,)
    degree : int
        Maximum total polynomial degree.
    bounds : (lo, hi) tuple or None
        Lower / upper bounds of each input. Inferred from X if None.
    param_names : list of str or None
        Optional parameter names (used by downstream tooling).
    max_nonzeros : int
        Sparse-fit term budget for the OMP solver (PyApprox path only). The
        effective budget is capped below the basis size and the sample count,
        so smaller training sets automatically use fewer terms.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    lo, hi = _bounds_or_inferred(X, bounds)

    if _PYAPPROX_AVAILABLE:
        return _fit_pce_pyapprox(X, y, degree, lo, hi, param_names, max_nonzeros)

    warnings.warn(
        "PyApprox is not available in this environment "
        f"({_PYAPPROX_ERROR}). Falling back to a pure-numpy "
        "orthonormal-Legendre PCE. Results are numerically equivalent for "
        "uniform inputs but this workshop is meant to run against the real "
        "PyApprox — please install it (see requirements.txt) and restart.",
        RuntimeWarning,
        stacklevel=2,
    )
    return _fit_pce_fallback(X, y, degree, lo, hi, param_names)


# ===========================================================================
# Gaussian-process surrogate (scikit-learn)
# ===========================================================================
def fit_gp_surrogate(
    X: np.ndarray,
    y: np.ndarray,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    param_names: Optional[list] = None,
    length_scale: float = 1.0,
    nugget: float = 1e-6,
) -> Surrogate:
    """Fit a scikit-learn Gaussian-process surrogate with an RBF kernel."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    X = np.atleast_2d(np.asarray(X, dtype=float))
    y = np.asarray(y, dtype=float).ravel()
    lo, hi = _bounds_or_inferred(X, bounds)
    X_unit = 2.0 * (X - lo) / (hi - lo + 1e-12) - 1.0

    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
        length_scale=length_scale, length_scale_bounds=(1e-2, 1e2)
    ) + WhiteKernel(noise_level=nugget, noise_level_bounds=(1e-10, 1e-1))

    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=4)
    gp.fit(X_unit, y)

    def _predict(X_new: np.ndarray) -> np.ndarray:
        Xn = 2.0 * (X_new - lo) / (hi - lo + 1e-12) - 1.0
        return gp.predict(Xn)

    return Surrogate(
        kind="gp",
        predict_fn=_predict,
        bounds=(lo, hi),
        param_names=param_names,
        extra={"engine": "sklearn", "model": gp},
    )


# ===========================================================================
# Validation metrics
# ===========================================================================
def validation_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute a small set of validation metrics."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "n_test": int(len(y_true))}


def pretty_metrics(metrics: dict) -> str:
    return (
        f"RMSE = {metrics['rmse']:.4f}  |  "
        f"MAE = {metrics['mae']:.4f}  |  "
        f"R²  = {metrics['r2']:.4f}  "
        f"(n_test = {metrics['n_test']})"
    )


# ===========================================================================
# Advanced experiments — small wrappers used by the "Going deeper" section
# ===========================================================================
def learning_curve(
    X_train, y_train, X_test, y_test, sizes,
    degree: int = 3, bounds=None, param_names=None,
) -> dict:
    """Validation R² of the PCE as the number of training runs grows.

    Answers the practitioner question "how many model runs do I actually need?"
    Fits on the first ``n`` training points for each ``n`` in ``sizes`` and
    scores on the held-out test set.
    """
    r2 = []
    for n in sizes:
        s = fit_pce_surrogate(X_train[:n], y_train[:n], degree=degree,
                              bounds=bounds, param_names=param_names)
        r2.append(validation_metrics(y_test, s.predict(X_test))["r2"])
    return {"sizes": list(sizes), "r2": r2}


def degree_sweep(
    X_train, y_train, X_test, y_test, degrees,
    bounds=None, param_names=None,
) -> dict:
    """Validation R² and candidate-basis size as the PCE degree increases.

    Shows the bias/variance trade-off: too low under-fits, too high would
    over-fit without the sparse solver keeping it in check.
    """
    r2, n_basis = [], []
    for d in degrees:
        s = fit_pce_surrogate(X_train, y_train, degree=d,
                              bounds=bounds, param_names=param_names)
        r2.append(validation_metrics(y_test, s.predict(X_test))["r2"])
        n_basis.append(s.extra["n_basis"])
    return {"degrees": list(degrees), "r2": r2, "n_basis": n_basis}
