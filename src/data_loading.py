"""
data_loading.py
---------------
File I/O for the workshop. Three jobs:

    1. Wrap toy dataset creation so the notebook just says
       ``load_toy_dataset(...)``.

    2. Load Sacramento (SAC-SMA) parameter samples + NSE output from CSV
       files. Column names are configurable so participants can plug in
       their own data.

    3. Provide / generate cached results for "fast mode" of the workshop.

The Sacramento CSV is expected to contain one column per parameter and one
column for the scalar output (default name: ``NSE``). The function
``load_sacramento_dataset`` takes optional ``param_columns`` and
``output_column`` arguments so you can override these without touching code.

If a real Sacramento CSV is not present, ``ensure_sacramento_data`` will
generate a synthetic but realistic dataset so the workshop is always
runnable. Replacing it with a real dataset is a single file copy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from .toy_models import make_toy_dataset, TOY_PARAM_NAMES

# ---------------------------------------------------------------------------
# Default file locations relative to the repository root
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
TOY_DIR = DATA_DIR / "toy"
SAC_DIR = DATA_DIR / "sacramento"
CACHE_DIR = DATA_DIR / "precomputed_results"

# Standard SAC-SMA 13-parameter set with conservative ranges from the literature.
SAC_PARAMETERS = {
    "UZTWM": (1.0, 150.0),
    "UZFWM": (1.0, 150.0),
    "UZK":   (0.1, 0.5),
    "PCTIM": (0.0, 0.1),
    "ADIMP": (0.0, 0.4),
    "ZPERC": (1.0, 250.0),
    "REXP":  (1.0, 5.0),
    "LZTWM": (1.0, 500.0),
    "LZFSM": (1.0, 1000.0),
    "LZFPM": (1.0, 1000.0),
    "LZSK":  (0.01, 0.25),
    "LZPK":  (0.0001, 0.025),
    "PFREE": (0.0, 0.6),
}
SAC_PARAM_NAMES = list(SAC_PARAMETERS.keys())

# Plain-English meaning + units + authoritative ranges (from the R model's
# Sample_generation.R) for each SAC-SMA parameter. Drives the notebook's
# glossary table, which complements the structure schematic.
SAC_PARAM_INFO = {
    "UZTWM": ("Upper-zone tension water capacity", "mm", 5, 300),
    "UZFWM": ("Upper-zone free water capacity (feeds interflow + percolation)", "mm", 5, 150),
    "UZK":   ("Upper-zone free water depletion (interflow recession) rate", "/day", 0.1, 0.75),
    "PCTIM": ("Permanent impervious-area fraction (always sheds runoff)", "fraction", 0.0, 0.10),
    "ADIMP": ("Additional impervious-area fraction (grows as soil saturates)", "fraction", 0.0, 0.40),
    "ZPERC": ("Maximum percolation-rate coefficient", "-", 5, 350),
    "REXP":  ("Percolation-curve exponent (shape)", "-", 1, 5),
    "LZTWM": ("Lower-zone tension water capacity", "mm", 10, 700),
    "LZFSM": ("Lower-zone supplemental free water capacity", "mm", 5, 500),
    "LZFPM": ("Lower-zone primary free water capacity", "mm", 100, 1200),
    "LZSK":  ("Lower-zone supplemental depletion (fast baseflow) rate", "/day", 0.01, 0.6),
    "LZPK":  ("Lower-zone primary depletion (slow baseflow) rate", "/day", 0.001, 0.05),
    "PFREE": ("Fraction of percolation passing straight to lower-zone free water", "fraction", 0.0, 0.9),
}


def sacramento_parameter_table():
    """Glossary of the 13 SAC-SMA parameters: meaning, units and range.
    Complements the structure schematic so the codes aren't just abstract."""
    rows = [{"parameter": k, "meaning": v[0], "units": v[1], "min": v[2], "max": v[3]}
            for k, v in SAC_PARAM_INFO.items()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Toy dataset wrapper
# ---------------------------------------------------------------------------
def load_toy_dataset(
    n_train: int = 40, n_test: int = 500, seed: int = 123
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(X_train, y_train, X_test, y_test)`` for the toy function."""
    return make_toy_dataset(n_train=n_train, n_test=n_test, seed=seed)


# ---------------------------------------------------------------------------
# Sacramento data
# ---------------------------------------------------------------------------
# Real Sobol-sequence design sizes available (PlainSamples / PlainOutput).
SAC_PLAIN_SIZES = [128, 256, 512, 1024, 2048, 4096, 8192]
SAC_DECADES = ["1970s", "1980s", "1990s", "2000s", "2010s"]


def sacramento_bounds():
    """Authoritative (lower, upper) arrays for the 13 parameters, in order."""
    lo = np.array([SAC_PARAM_INFO[n][2] for n in SAC_PARAM_NAMES], dtype=float)
    hi = np.array([SAC_PARAM_INFO[n][3] for n in SAC_PARAM_NAMES], dtype=float)
    return lo, hi


def load_sacramento_design(n_samples: int = 2048, decade: str = "1990s"):
    """Load one real (parameters -> NSE) design for a given decade.

    Reads a Sobol-sequence parameter design of size ``n_samples`` and the
    SAC-SMA model's NSE for each run. Returns ``(X (n, 13), y (n,))``; the
    samples file and the NSE file are row-aligned (row i of one matches row i
    of the other).
    """
    sfile = SAC_DIR / "PlainSamples" / f"sobol_seq_{n_samples}.csv"
    ofile = (SAC_DIR / "PlainOutput" / decade /
             f"sacramento_model_outputs_nse_{n_samples}.csv")
    for f in (sfile, ofile):
        if not f.exists():
            raise FileNotFoundError(
                f"Missing real Sacramento data file: {f}\n"
                f"Expected sizes {SAC_PLAIN_SIZES} and decades {SAC_DECADES}."
            )
    X = pd.read_csv(sfile).to_numpy(dtype=float)         # 13 params, physical units
    y = pd.read_csv(ofile)["results"].to_numpy(dtype=float)   # NSE per run
    return X, y


def load_sacramento_dataset(
    decade: str = "1990s",
    n_samples: int = 2048,
    test_fraction: float = 0.25,
    seed: int = 123,
) -> dict:
    """
    Load the **real** SAC-SMA surrogate-training data and split train / test.

    The model (run separately in R) was evaluated on a Sobol-sequence design of
    the 13 SAC-SMA parameters; the quantity of interest is NSE on the Gingera
    (Cotter River) streamflow for the chosen ``decade``. Parameter bounds are
    the authoritative literature ranges (``SAC_PARAM_INFO``), not the sample
    min/max.

    Parameters
    ----------
    decade : str         one of SAC_DECADES (default "1990s")
    n_samples : int      design size to use, one of SAC_PLAIN_SIZES
    test_fraction : float  fraction held out for validation
    seed : int           reproducible split

    Returns a dict with X_train/y_train/X_test/y_test, param_names, bounds
    (lower, upper), full_df, decade and n_samples.
    """
    X, y = load_sacramento_design(n_samples, decade)
    names = [n.upper() for n in SAC_PARAM_NAMES]        # display names (UZFWM, ...)
    lower, upper = sacramento_bounds()

    rng = np.random.default_rng(seed)
    idx = np.arange(X.shape[0])
    rng.shuffle(idx)
    n_test = max(1, int(round(test_fraction * len(idx))))
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    full = pd.DataFrame(X, columns=names)
    full["NSE"] = y
    return {
        "X_train": X[train_idx], "y_train": y[train_idx],
        "X_test":  X[test_idx],  "y_test":  y[test_idx],
        "param_names": names,
        "bounds": (lower, upper),
        "full_df": full,
        "decade": decade,
        "n_samples": n_samples,
    }


def ensure_sacramento_data(csv_path: Path, n_samples: int = 600, seed: int = 42) -> None:
    """
    Create a synthetic but realistic Sacramento parameter/NSE CSV if missing.

    The synthetic response mimics the qualitative behaviour reported in the
    SAC-SMA sensitivity literature: a handful of storage / recession
    parameters dominate NSE; many others have small or negligible effect.

    Replace this file with a real dataset of identical layout for production.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Latin Hypercube-ish uniform sampling in each parameter's range
    n_dim = len(SAC_PARAMETERS)
    u = (np.arange(n_samples)[:, None] + rng.uniform(0, 1, size=(n_samples, n_dim))) / n_samples
    for d in range(n_dim):
        rng.shuffle(u[:, d])

    lows = np.array([lo for lo, _ in SAC_PARAMETERS.values()])
    highs = np.array([hi for _, hi in SAC_PARAMETERS.values()])
    samples = lows + u * (highs - lows)
    df = pd.DataFrame(samples, columns=SAC_PARAM_NAMES)

    # Normalise each column to [0,1] for the synthetic response
    norm = (df.values - lows) / (highs - lows)

    # Weights: a few influential, several weak, the rest near-zero.
    # Order matches SAC_PARAM_NAMES.
    weights_main = np.array(
        [0.05, 0.30, 0.10, 0.02, 0.04, 0.15, 0.03, 0.06, 0.08, 0.25, 0.18, 0.05, 0.02]
    )
    # Interaction: UZFWM (idx 1) x LZFPM (idx 9) — common in SAC-SMA sensitivity reports
    interaction = 0.20 * norm[:, 1] * norm[:, 9]
    # Mild non-linearity on LZSK (idx 10)
    nonlin = 0.10 * (norm[:, 10] - 0.5) ** 2

    raw = norm @ weights_main + interaction - nonlin
    # Map to NSE-like range (-1, 1); add small noise
    raw = (raw - raw.mean()) / (raw.std() + 1e-9)
    nse = np.tanh(0.9 * raw + 0.3) + rng.normal(0.0, 0.02, size=n_samples)

    df["NSE"] = nse
    df.to_csv(csv_path, index=False)


# ---------------------------------------------------------------------------
# Cached results for "fast mode"
# ---------------------------------------------------------------------------
def precomputed_path(name: str) -> Path:
    """Return the path to a cached results file (creating the dir if needed)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def save_cache(name: str, df: pd.DataFrame) -> Path:
    p = precomputed_path(name)
    df.to_csv(p, index=False)
    return p


def load_cache(name: str) -> Optional[pd.DataFrame]:
    p = precomputed_path(name)
    if not p.exists():
        return None
    return pd.read_csv(p)
