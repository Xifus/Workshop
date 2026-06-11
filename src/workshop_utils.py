"""
workshop_utils.py
-----------------
Small utilities used throughout the workshop notebook:

    * deterministic seeding,
    * environment checks (Colab? PyApprox available?),
    * tidy status messages,
    * file existence helpers with friendly error messages.

These are deliberately tiny so the workshop teaches modelling, not plumbing.
"""

from __future__ import annotations

import os
import sys
import random
from pathlib import Path
from typing import Iterable

import numpy as np


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------
def set_seed(seed: int = 123) -> None:
    """Seed Python, NumPy and (if present) PyTorch for repeatable workshops."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # only if torch happens to be installed
        import torch  # type: ignore
        torch.manual_seed(seed)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Environment introspection
# ---------------------------------------------------------------------------
def in_colab() -> bool:
    """Return True if we are running inside Google Colab."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def have_pyapprox() -> bool:
    """Return True if PyApprox can be imported."""
    try:
        import pyapprox  # noqa: F401
        from pyapprox.surrogates.affine import create_pce  # noqa: F401  (2.0 API)
        return True
    except Exception:
        return False


def environment_report() -> dict:
    """One-shot summary of the run environment, useful at the top of the notebook."""
    report = {
        "python": sys.version.split()[0],
        "colab": in_colab(),
        "pyapprox": have_pyapprox(),
        "numpy": np.__version__,
    }
    try:
        import pandas as pd
        report["pandas"] = pd.__version__
    except Exception:
        report["pandas"] = "missing"
    try:
        import sklearn
        report["sklearn"] = sklearn.__version__
    except Exception:
        report["sklearn"] = "missing"
    return report


def print_environment_report() -> None:
    """Pretty-print the environment report, with a loud warning if PyApprox is missing."""
    rep = environment_report()
    print("Workshop environment")
    print("-" * 32)
    for k, v in rep.items():
        print(f"  {k:<10s} : {v}")
    if not rep["pyapprox"]:
        print(
            "\n  WARNING: PyApprox is NOT installed in this kernel.\n"
            "  The workshop is designed to run against the real PyApprox.\n"
            "  Re-run the setup cell, or install manually with:\n"
            "      !pip install pyapprox\n"
            "  The notebook will continue using a numpy fallback, but the\n"
            "  PyApprox-specific narrative will be degraded."
        )


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def require_files(paths: Iterable[os.PathLike]) -> None:
    """Raise a clear error if any required file is missing."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        bullet = "\n  - ".join(missing)
        raise FileNotFoundError(
            "The following required files were not found:\n  - "
            + bullet
            + "\nCheck the data/ directory or re-run the setup cell."
        )


def status(msg: str) -> None:
    """Print a short, consistently-formatted status line."""
    print(f"[workshop] {msg}")
