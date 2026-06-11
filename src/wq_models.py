"""
wq_models.py
------------
A small, self-contained **water-quality** toy model used in the transfer
section of the workshop. Its only job is to make the "same workflow, new
problem" story concrete: we feed water-quality-flavoured parameters through a
cheap synthetic model, summarise the daily concentration series with a
regulatory-style **exceedance frequency** QoI, and then run the *identical*
surrogate -> Sobol pipeline used for the hydrology case.

The model is deliberately simple and transparent — it is a teaching device,
not a calibrated reactive-transport model. Five interpretable parameters drive
a one-year daily in-stream concentration:

    L  : pollutant loading rate        (higher  -> more concentration)
    k  : first-order decay rate /day   (higher  -> less)
    v  : settling velocity /day        (higher  -> less)
    Q0 : baseflow / dilution           (higher  -> less)
    T  : temperature factor            (amplifies decay k)

Concentration on day t:

    C(t) = L * season(t) / ( flow(t) * (1 + (k*T + v) * tau) )

with a seasonal loading peak, a later seasonal flow (dilution) peak, and a
fixed in-stream residence time ``tau``. The QoI is the fraction of days the
concentration exceeds a threshold — a metric a regulator actually cares about.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

WQ_PARAM_NAMES = ["L_load", "k_decay", "v_settle", "Q0_dilution", "T_temp"]
WQ_LOWER = np.array([0.5, 0.02, 0.0, 1.0, 0.5])
WQ_UPPER = np.array([5.0, 0.40, 0.2, 10.0, 1.5])

_N_DAYS = 365
_TAU = 5.0                      # in-stream residence time (days)
_DEFAULT_THRESHOLD = 0.5        # concentration threshold for "exceedance"


def _daily_profiles(n_days: int = _N_DAYS):
    """Seasonal loading and flow shape factors (dimensionless, length n_days)."""
    t = np.arange(n_days)
    season = 1.0 + 0.6 * np.sin(2 * np.pi * (t - 60) / n_days)    # load peak ~spring
    flow_shape = 1.0 + 0.5 * np.sin(2 * np.pi * (t - 200) / n_days)  # flow peak later
    return season, flow_shape


def wq_concentration_series(params, n_days: int = _N_DAYS) -> np.ndarray:
    """Daily concentration series for a single parameter set (length n_days).

    ``params`` is a length-5 array in the order of ``WQ_PARAM_NAMES``.
    """
    L, k, v, Q0, T = (float(p) for p in np.asarray(params, dtype=float).ravel())
    season, flow_shape = _daily_profiles(n_days)
    flow = Q0 * flow_shape
    removal = 1.0 + (k * T + v) * _TAU
    return L * season / (flow * removal)


def wq_exceedance_qoi(
    X: np.ndarray, threshold: float = _DEFAULT_THRESHOLD, n_days: int = _N_DAYS
) -> np.ndarray:
    """Vectorised exceedance frequency for many parameter sets.

    Parameters
    ----------
    X : array (n_samples, 5)
        Columns in the order of ``WQ_PARAM_NAMES``.
    threshold : float
        Concentration above which a day counts as an exceedance.

    Returns
    -------
    y : array (n_samples,)
        Fraction of the year each parameter set spends above ``threshold``.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    L, k, v, Q0, T = (X[:, i] for i in range(5))
    season, flow_shape = _daily_profiles(n_days)              # (n_days,)
    flow = Q0[:, None] * flow_shape[None, :]                  # (n, n_days)
    removal = 1.0 + (k * T + v)[:, None] * _TAU               # (n, 1)
    C = (L[:, None] * season[None, :]) / (flow * removal)     # (n, n_days)
    return np.mean(C > threshold, axis=1)


def _sample_wq_inputs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Latin-Hypercube-style uniform design on the 5 WQ parameter ranges."""
    d = len(WQ_PARAM_NAMES)
    u = (np.arange(n)[:, None] + rng.uniform(0, 1, size=(n, d))) / n
    for j in range(d):
        rng.shuffle(u[:, j])
    return WQ_LOWER + u * (WQ_UPPER - WQ_LOWER)


def make_wq_dataset(
    n_train: int = 250,
    n_test: int = 400,
    seed: int = 123,
    threshold: float = _DEFAULT_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build train/test designs and exceedance-frequency QoI for the WQ model.

    Returns ``X_train, y_train, X_test, y_test, threshold``.
    """
    rng = np.random.default_rng(seed)
    X_train = _sample_wq_inputs(n_train, rng)
    X_test = _sample_wq_inputs(n_test, rng)
    y_train = wq_exceedance_qoi(X_train, threshold)
    y_test = wq_exceedance_qoi(X_test, threshold)
    return X_train, y_train, X_test, y_test, threshold
