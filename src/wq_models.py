"""
wq_models.py
------------
A small, self-contained **water-quality** model used in the transfer section of
the workshop. Its only job is to make the "same workflow, new problem" story
concrete, on a constituent water-quality modellers recognise: **BOD**
(Biochemical Oxygen Demand — the oxygen micro-organisms consume as they break
down organic matter; a standard measure of organic pollution).

The model is a deliberately simple, transparent picture of one river reach — a
teaching device, not a calibrated reactive-transport model. An upstream **BOD
load** is **diluted** by river flow and removed by first-order **decay** (faster
when **warmer**) and **settling**, giving a daily in-stream BOD concentration
(mg/L) for one year. Five interpretable parameters drive it:

    BOD_load     upstream / effluent BOD load        (higher -> more BOD)
    decay        first-order BOD decay rate k_d /day (higher -> less)
    settling     settling-loss rate of BOD     /day  (higher -> less)
    dilution     river flow that dilutes the load    (higher -> less)
    temperature  temperature factor on decay         (warmer -> faster decay)

In-stream BOD on day t:

    BOD(t) = scale * load * season(t)
             / ( flow(t) * (1 + (decay*temperature + settling) * tau) )

with a seasonal loading peak, a later seasonal flow (dilution) peak, and a fixed
in-stream residence time ``tau``. ``scale`` just puts the output in a realistic
mg/L range. The QoI is the **exceedance frequency**: the fraction of days BOD
exceeds a regulatory limit — a metric a regulator actually cares about.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

# (meaning, units, min, max) for each parameter — the workshop glossary.
WQ_PARAM_INFO = {
    "BOD_load":    ("Upstream / effluent BOD load entering the reach", "rel. load", 0.5, 5.0),
    "decay":       ("First-order BOD decay rate k_d (microbial breakdown)", "/day", 0.02, 0.40),
    "settling":    ("Settling-loss rate of particulate BOD", "/day", 0.0, 0.20),
    "dilution":    ("River flow diluting the load (higher -> lower BOD)", "rel. flow", 1.0, 10.0),
    "temperature": ("Temperature factor on decay (warmer -> faster decay)", "factor", 0.5, 1.5),
}

WQ_PARAM_NAMES = list(WQ_PARAM_INFO)
WQ_LOWER = np.array([v[2] for v in WQ_PARAM_INFO.values()])
WQ_UPPER = np.array([v[3] for v in WQ_PARAM_INFO.values()])

_N_DAYS = 365
_TAU = 5.0                      # in-stream residence time (days)
_MGL = 10.0                     # scale to put in-stream BOD in a realistic mg/L range
_DEFAULT_THRESHOLD = 3.0        # BOD limit (mg/L) for "exceedance"


def wq_parameter_table():
    """Glossary of the five BOD-model parameters: meaning, units and range."""
    rows = [{"parameter": k, "meaning": v[0], "units": v[1], "min": v[2], "max": v[3]}
            for k, v in WQ_PARAM_INFO.items()]
    return pd.DataFrame(rows)


def _daily_profiles(n_days: int = _N_DAYS):
    """Seasonal loading and flow shape factors (dimensionless, length n_days)."""
    t = np.arange(n_days)
    season = 1.0 + 0.6 * np.sin(2 * np.pi * (t - 60) / n_days)    # load peak ~spring
    flow_shape = 1.0 + 0.5 * np.sin(2 * np.pi * (t - 200) / n_days)  # flow peak later
    return season, flow_shape


def wq_concentration_series(params, n_days: int = _N_DAYS) -> np.ndarray:
    """Daily in-stream BOD series (mg/L) for a single parameter set (length n_days).

    ``params`` is a length-5 array in the order of ``WQ_PARAM_NAMES``.
    """
    load, decay, settling, dilution, temp = (
        float(p) for p in np.asarray(params, dtype=float).ravel())
    season, flow_shape = _daily_profiles(n_days)
    flow = dilution * flow_shape
    removal = 1.0 + (decay * temp + settling) * _TAU
    return _MGL * load * season / (flow * removal)


def wq_exceedance_qoi(
    X: np.ndarray, threshold: float = _DEFAULT_THRESHOLD, n_days: int = _N_DAYS
) -> np.ndarray:
    """Vectorised exceedance frequency for many parameter sets.

    Parameters
    ----------
    X : array (n_samples, 5)
        Columns in the order of ``WQ_PARAM_NAMES``.
    threshold : float
        In-stream BOD (mg/L) above which a day counts as an exceedance.

    Returns
    -------
    y : array (n_samples,)
        Fraction of the year each parameter set spends above ``threshold``.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    load, decay, settling, dilution, temp = (X[:, i] for i in range(5))
    season, flow_shape = _daily_profiles(n_days)             # (n_days,)
    flow = dilution[:, None] * flow_shape[None, :]           # (n, n_days)
    removal = 1.0 + (decay * temp + settling)[:, None] * _TAU   # (n, 1)
    bod = _MGL * (load[:, None] * season[None, :]) / (flow * removal)  # (n, n_days)
    return np.mean(bod > threshold, axis=1)


def _sample_wq_inputs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Latin-Hypercube-style uniform design on the 5 parameter ranges."""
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
    """Build train/test designs and the BOD exceedance-frequency QoI.

    Returns ``X_train, y_train, X_test, y_test, threshold``.
    """
    rng = np.random.default_rng(seed)
    X_train = _sample_wq_inputs(n_train, rng)
    X_test = _sample_wq_inputs(n_test, rng)
    y_train = wq_exceedance_qoi(X_train, threshold)
    y_test = wq_exceedance_qoi(X_test, threshold)
    return X_train, y_train, X_test, y_test, threshold
