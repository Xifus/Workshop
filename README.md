# Surrogate Modelling for Environmental Model Sensitivity Analysis
**A PyApprox follow-along, from a toy function to a 13-parameter hydrology model**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xifus/Workshop/blob/main/workshop_notebook.ipynb)

A ~1.5-hour workshop on using surrogate models to obtain defensible global
sensitivity information when the underlying model is expensive to run. It is
written for a **mixed, non-coding audience** — you can run the whole thing in a
browser without installing anything or writing any code. The notebook walks
through:

1. A 3-input environmental toy function you can *see* (rainfall × soil × decay),
   with the answer known in advance from its formula.
2. Fitting and validating a Polynomial Chaos Expansion (PCE) surrogate.
3. Computing Sobol main and total sensitivity indices, cross-checked against a
   brute-force Monte-Carlo "ground truth".
4. The same workflow on a **real SAC-SMA (Sacramento) rainfall–runoff** case —
   13 parameters, NSE as the quantity of interest, run on the Cotter River at
   Gingera. Four results: a validated surrogate (R² ≈ 0.91), an **ADIMP-led**
   Sobol ranking, a **cross-check** against a direct ~15,000-run Saltelli
   calculation, and a **convergence** study ("how many runs do we need?").
5. A "how many runs / why R² is not enough" convergence and stability check.
6. Optional deeper experiments (learning curve, degree sweep, bootstrap CIs).
7. A *worked* transfer to water-quality modelling (an exceedance-frequency QoI),
   plus a checklist for applying the workflow to your own model.

The notebook is heavily annotated for a workshop setting: plain-English term
definitions on first use, "how to read it" notes after every figure, and
colour-coded **PREDICT / DISCUSS / CHECK-IN / FROM THE TALK** boxes.

---

## Run it in Google Colab (zero setup)

Click the **Open in Colab** badge above, then choose **Runtime → Run all** — or
run the cells top to bottom to follow along live.

The first three cells (1) download the workshop from GitHub (`git clone`),
(2) install PyApprox, and (3) import everything. Your green light is the line
**`pyapprox : True`** printed by the third cell.

> You do **not** need a Google account to view, but you need one to *run* a
> Colab notebook. No API keys, no GPU, no payment.

## Running modes

Two flags at the top of the notebook control how it executes:

```python
WORKSHOP_MODE = "fast"   # "fast" loads the cached scans (Section 11)
RUN_FULL      = False    # True re-runs those scans from scratch
SEED          = 123      # fixes all random draws so the figures are reproducible
```

* **Fast mode** (`"fast"`): the Section 11 convergence/stability scans load from
  `data/precomputed_results/` and render instantly — best for a live run.
* **Full mode** (`"full"` or `RUN_FULL=True`): recomputes those scans in the
  notebook. Still only a few seconds on a Colab CPU.

## Folder layout

```
.
├── workshop_notebook.ipynb        ← the workshop (run this)
├── requirements.txt
├── README.md
│
├── data/
│   ├── toy/                       (toy data is generated on the fly)
│   ├── sacramento/                ← REAL SAC-SMA data
│   │   ├── PlainSamples/          ← Sobol-sequence parameter designs (N=128..8192)
│   │   ├── PlainOutput/1990s/     ← NSE for each run
│   │   ├── gingera_best_fit_1990s.csv   ← best-param simulated vs observed flow
│   │   ├── sobol_true_1990s.csv         ← direct Saltelli "truth" (~15,000 runs)
│   │   ├── gingera_map.png              ← study-area map
│   │   └── sac_schematic.png            ← model-structure schematic
│   └── precomputed_results/       ← cached predictions, metrics, indices,
│                                     sac_stability.csv, sac_convergence.csv
│
├── src/                           ← helper library the notebook imports
│   ├── __init__.py
│   ├── workshop_utils.py
│   ├── toy_models.py
│   ├── wq_models.py               ← synthetic water-quality model (Section 13)
│   ├── data_loading.py            ← real Sacramento loaders + caches
│   ├── surrogate_tools.py         ← PCE wrapper + GP + learning_curve / degree_sweep
│   ├── sensitivity_tools.py       ← Sobol + Monte-Carlo + bootstrap
│   └── plotting_tools.py
│
└── optional/
    └── advanced_experiments.ipynb ← GP-vs-PCE, MC-Sobol on a GP, degree sweep
```

## Plugging in your own model's data

The workshop ships with **real** SAC-SMA runs. To analyse *your* model, run it at
a space-filling design of a few hundred to a few thousand parameter sets, save
the parameters and a single scalar quantity of interest, then point
`load_sacramento_dataset` (in `src/data_loading.py`) at your files — or adapt
`load_sacramento_design` to your CSV layout (one row per run, one column per
parameter, one QoI column), and set the parameter bounds to your literature
ranges. The rest of the notebook (fit → validate → rank → cross-check →
converge) is unchanged. If you swap the data, set `WORKSHOP_MODE = "full"` so
the Section 11 scans recompute live instead of loading the shipped cache.

## PyApprox: the engine of the workshop

This workshop is built around **[PyApprox](https://github.com/sandialabs/pyapprox)**
(version **2.x**). The setup cell installs it with `pip install pyapprox` — a
pure-Python wheel whose dependencies (numpy, scipy, matplotlib, torch) are
already present in Colab, so it installs in seconds with no compiler. The
helpers in `src/` wrap its public API:

* PCE fitting: `pyapprox.surrogates.affine.create_pce(...)` + `pce.fit(...)`
  with a sparse `OMPSolver`.
* Sobol indices from a PCE:
  `pyapprox.sensitivity.variance_based.pce.main_effect_sobol_indices` and
  `total_sobol_indices`.
* Variable specification: `pyapprox.probability.UniformMarginal` +
  `pyapprox.surrogates.affine.univariate.factory.create_basis_1d`.

The wrappers accept sklearn-style `(n_samples, d)` arrays and `(lower, upper)`
bounds so the notebook stays readable; nothing in the surrogate or sensitivity
computation is re-implemented — PyApprox does the work.

> **Numpy fallback.** If PyApprox cannot be imported (rare), the helpers print
> a loud warning and use an equivalent orthonormal-Legendre PCE in pure numpy
> so the workshop still runs. Investigate the install error rather than relying
> on the fallback — the live demonstration of the package is the point.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: src` | Re-run the **first** setup cell — on Colab it clones the repo and `cd`s into it so `src/` is importable. |
| `FileNotFoundError` for a data file | Re-run the **first** setup cell (the clone), or run locally from the repo root. |
| Output says `pyapprox : False` | Re-run the **install** cell, then the **import** cell. The notebook would otherwise use the numpy fallback. |
| `RAM warning` on Colab | Restart the runtime; the workshop never needs more than ~1 GB. |

## Acknowledgements & citation

* PyApprox: J. D. Jakeman et al. *PyApprox: A Python Package for Surrogate
  Modeling and Uncertainty Quantification*. Sandia National Laboratories.
  <https://github.com/sandialabs/pyapprox>.
* SAC-SMA: Burnash, R. J. C. *The NWS River Forecast System — Catchment
  Modeling*. In V. P. Singh (ed.), *Computer Models of Watershed Hydrology*, 1995.
* Sobol indices: Saltelli, A. et al. *Variance based sensitivity analysis of
  model output*. Computer Physics Communications, 2010.

If you use this workshop or its helper code, please cite the PyApprox project
and acknowledge this repository.
