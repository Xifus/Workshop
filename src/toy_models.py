"""
toy_models.py
-------------
Small, environmentally-flavoured test function used in the first half of
the workshop. The intent is *only* to teach the surrogate / sensitivity
workflow on something we can plot and reason about.

The toy function uses three dimensionless "factors" that loosely echo the
controls in a rainfall--runoff model:

    R  : rainfall factor          (range [-1, 1])
    S  : soil-storage factor      (range [-1, 1])
    D  : decay / loading factor   (range [-1, 1])

The output Y is a unit-less catchment response. It is constructed so that:

    * R has a strong main effect,
    * S has a moderate main effect plus a clear R*S interaction,
    * D has a small main effect and contributes mostly noise.

This pattern gives a Sobol bar chart with a clear story.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# Parameter names used everywhere downstream
TOY_PARAM_NAMES = ["R_rainfall", "S_soil", "D_decay"]
TOY_LOWER = np.array([-1.0, -1.0, -1.0])
TOY_UPPER = np.array([1.0, 1.0, 1.0])


def toy_response(X: np.ndarray) -> np.ndarray:
    """
    Vectorised evaluation of the toy catchment function.

    Parameters
    ----------
    X : array of shape (n_samples, 3)
        Columns are (R, S, D), each in [-1, 1].

    Returns
    -------
    y : array of shape (n_samples,)
    """
    X = np.atleast_2d(X)
    R, S, D = X[:, 0], X[:, 1], X[:, 2]

    # Main effects:
    main_R = 1.5 * R + 0.4 * R ** 2          # strong, slightly non-linear
    main_S = 0.7 * S                          # moderate, linear
    main_D = 0.15 * np.sin(np.pi * D)         # small, oscillatory

    # Interaction (R and S together amplify response):
    interaction_RS = 0.6 * R * S

    return main_R + main_S + main_D + interaction_RS


def sample_toy_inputs(n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Uniform LHS-like sample on [-1, 1]^3 using simple stratified uniform draws."""
    if rng is None:
        rng = np.random.default_rng()
    # Latin Hypercube-style sampling without external dependency
    u = (np.arange(n) + rng.uniform(0, 1, size=(3, n))) / n
    for d in range(3):
        rng.shuffle(u[d])
    return (u.T * 2.0) - 1.0  # map [0,1] -> [-1,1]


def make_toy_dataset(
    n_train: int = 40,
    n_test: int = 500,
    seed: int = 123,
    noise_std: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a small train set and a generous test set for visual validation.

    Returns
    -------
    X_train, y_train, X_test, y_test
    """
    rng = np.random.default_rng(seed)
    X_train = sample_toy_inputs(n_train, rng)
    X_test = sample_toy_inputs(n_test, rng)
    y_train = toy_response(X_train)
    y_test = toy_response(X_test)
    if noise_std > 0:
        y_train = y_train + rng.normal(0.0, noise_std, size=y_train.shape)
    return X_train, y_train, X_test, y_test


# ---------------------------------------------------------------------------
# Reference / "ground-truth" sensitivity indices (estimated by large MC sample).
# Useful only as a teaching cross-check against surrogate-derived indices.
# ---------------------------------------------------------------------------
def reference_sobol_indices(
    n_samples: int = 200_000, seed: int = 7
) -> dict:
    """
    Estimate Sobol main and total indices for the toy function by direct
    Monte-Carlo (Saltelli-style pick-and-freeze) on the true function.

    The toy function is cheap, so this is "ground truth" for the workshop.
    """
    rng = np.random.default_rng(seed)
    d = 3
    A = rng.uniform(-1.0, 1.0, size=(n_samples, d))
    B = rng.uniform(-1.0, 1.0, size=(n_samples, d))
    yA = toy_response(A)
    yB = toy_response(B)
    var_y = np.var(np.concatenate([yA, yB]))

    first = np.zeros(d)
    total = np.zeros(d)
    for i in range(d):
        AB_i = A.copy()
        AB_i[:, i] = B[:, i]
        yAB_i = toy_response(AB_i)
        # Saltelli 2010 estimators (Jansen / Saltelli)
        first[i] = np.mean(yB * (yAB_i - yA)) / var_y
        total[i] = 0.5 * np.mean((yA - yAB_i) ** 2) / var_y

    return {
        "names": TOY_PARAM_NAMES,
        "S1": np.clip(first, 0.0, None),
        "ST": np.clip(total, 0.0, None),
    }
