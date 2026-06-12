"""
plotting_tools.py
-----------------
All matplotlib figures used in the workshop, written so the notebook
only ever needs a one-line call.

Design goals:
    * clean, no decorative clutter,
    * consistent colour palette,
    * readable on a projector,
    * never depend on optional third-party plotting libraries.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# A small, projector-safe palette
PALETTE = {
    "primary": "#1f4e79",
    "secondary": "#c0504d",
    "accent": "#7f7f7f",
    "soft": "#bdd7ee",
    "bar_s1": "#1f4e79",
    "bar_st": "#9dc3e6",
    "interaction": "#c0504d",
    "grid": "#e0e0e0",
}


def _cbox(ax, x, y, w, h, label, edge, fc, fs=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                 boxstyle="round,pad=0.05", linewidth=1.5, edgecolor=edge,
                 facecolor=fc))
    ax.text(x, y, label, ha="center", va="center", fontsize=fs)


def _carrow(ax, p0, p1, color=PALETTE["accent"]):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=15,
                 color=color, linewidth=1.6))


# ---------------------------------------------------------------------------
# 21. Runs-convergence: prediction (R^2) settles before sensitivity (indices)
# ---------------------------------------------------------------------------
def plot_runs_convergence(sizes, r2, index_gap, target=0.9, figsize=(7.6, 5.8),
                          gap_label="how much the indices\nare still moving"):
    """Two stacked panels vs training-set size (log x): top = validation R²
    (prediction, plateaus early); bottom = how much the Sobol indices are still
    changing relative to their settled (large-N) values (keeps shrinking). The
    visual gap is the 'R² is not enough for sensitivity' message. NOTE: this is
    self-convergence (vs the settled estimate), which → 0; the *accuracy vs the
    true Saltelli indices* is a separate, honest story shown in the cross-check
    panel (it plateaus at a small offset)."""
    _style()
    sizes = np.asarray(sizes, dtype=float)
    fig, (a, b) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                               constrained_layout=True)
    a.plot(sizes, r2, marker="o", lw=2, color=PALETTE["primary"])
    a.axhline(target, ls="--", lw=1, color=PALETTE["accent"],
              label=f"R² = {target:g}")
    a.set_ylabel("validation R²\n(prediction)")
    a.set_ylim(min(0.0, float(np.min(r2)) - 0.05), 1.02)
    a.set_title("Prediction accuracy settles fast…", loc="left")
    a.legend(loc="lower right", fontsize=9)
    b.plot(sizes, index_gap, marker="s", lw=2, color=PALETTE["secondary"])
    b.set_ylabel(gap_label)
    b.set_xlabel("number of training runs (N)")
    b.set_xscale("log", base=2)
    b.set_xticks(sizes); b.set_xticklabels([str(int(s)) for s in sizes])
    b.set_ylim(0, max(0.02, float(np.max(index_gap)) * 1.1))
    b.set_title("…but the sensitivity indices keep moving", loc="left")
    return fig


# ---------------------------------------------------------------------------
# 22. Cross-check: surrogate (PCE) Sobol vs true sampled (Saltelli) Sobol
# ---------------------------------------------------------------------------
def plot_sobol_crosscheck(true_df, pce_df, max_params=8, figsize=(8, 5),
                          title="Surrogate vs direct: total Sobol index (ST)"):
    """Side-by-side ST bars: the direct Saltelli 'truth' (many runs) vs the PCE
    surrogate (few runs). Close bars = the cheap surrogate recovered the
    expensive answer."""
    _style()
    order = list(true_df.sort_values("ST", ascending=False)["parameter"])[:max_params][::-1]
    tmap = dict(zip(true_df["parameter"], true_df["ST"]))
    pmap = dict(zip(pce_df["parameter"], pce_df["ST"]))
    y = np.arange(len(order)); h = 0.4
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(y + h / 2, [tmap[p] for p in order], height=h,
            color=PALETTE["secondary"], label="direct Saltelli (≈15k runs)")
    ax.barh(y - h / 2, [pmap.get(p, 0.0) for p in order], height=h,
            color=PALETTE["bar_st"], label="PCE surrogate (few runs)")
    ax.set_yticks(y); ax.set_yticklabels(order)
    ax.set_xlabel("total Sobol index, ST")
    ax.set_title(title); ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 23. Concept: what a surrogate is
# ---------------------------------------------------------------------------
def plot_concept_surrogate(figsize=(10, 2.6)):
    """Schematic: a few expensive runs train a cheap surrogate used millions of times."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.4); ax.axis("off")
    pri, sec, soft = PALETTE["primary"], PALETTE["secondary"], PALETTE["soft"]
    _cbox(ax, 1.5, 1.2, 2.4, 1.2, "Expensive model\n(minutes–hours\nper run)", sec, "#f3d9d8")
    _cbox(ax, 4.4, 1.2, 2.0, 1.2, "Run it a few\nhundred times", pri, soft)
    _cbox(ax, 7.0, 1.2, 1.8, 1.2, "Fit a fast\nsurrogate", pri, soft)
    _cbox(ax, 9.2, 1.2, 1.4, 1.2, "Millions of\ncheap evals", pri, "white")
    for x0, x1 in ((2.7, 3.4), (5.4, 6.1), (7.9, 8.5)):
        _carrow(ax, (x0, 1.2), (x1, 1.2))
    ax.set_title("A surrogate: trade a few expensive runs for unlimited cheap ones",
                 loc="left", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 24. Concept: why a PCE gives Sobol indices "for free" (variance split)
# ---------------------------------------------------------------------------
def plot_concept_variance_split(figsize=(9.5, 3.0)):
    """One bar = the output's total variance, split into coloured shares per
    input (+ interactions). Each share IS that input's Sobol index."""
    import matplotlib.patheffects as pe
    _style()
    # (label, fraction, colour, light_background?)
    parts = [("input A\n(alone)", 0.50, PALETTE["bar_s1"], False),
             ("input B", 0.18, PALETTE["bar_st"], True),
             ("input C", 0.07, PALETTE["soft"], True),
             ("others", 0.10, PALETTE["accent"], False),
             ("A×B\ninteraction", 0.15, PALETTE["interaction"], False)]
    fig, ax = plt.subplots(figsize=figsize)
    ax.grid(False)                           # no gridlines bleeding through the bar
    left = 0.0
    narrow = 0                               # counter to stagger the small callouts
    for label, frac, color, light in parts:
        ax.barh(0, frac, left=left, height=0.7, color=color, edgecolor="white",
                linewidth=2)
        cx = left + frac / 2
        pct = f"{frac*100:.0f}%"
        if frac >= 0.12:                     # wide enough: label sits inside
            txt = ax.text(cx, 0, f"{label}\n{pct}", ha="center", va="center",
                          fontsize=12, fontweight="bold",
                          color="black" if light else "white")
            if not light:                    # white outline on dark fill = crisp
                txt.set_path_effects([pe.withStroke(linewidth=2.5, foreground=color)])
        else:                                # narrow: label above, staggered high/low
            y = 1.02 if narrow % 2 == 0 else 0.60
            narrow += 1
            short = label.replace(chr(10), " ")
            ax.annotate(f"{short} · {pct}", xy=(cx, 0.36), xytext=(cx, y),
                        ha="center", va="bottom", fontsize=11, fontweight="bold",
                        color=PALETTE["primary"],
                        arrowprops=dict(arrowstyle="-", color=PALETTE["accent"],
                                        linewidth=1.2))
        left += frac
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, 1.45); ax.set_yticks([])
    ax.set_xlabel("share of the output's total variance", fontsize=11)
    ax.set_title("Sobol index = each input's slice of the output variance\n"
                 "(a PCE reads these straight from its coefficients)",
                 loc="left", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 25. Concept: main (S1) vs total (ST) — the gap is interaction
# ---------------------------------------------------------------------------
def plot_concept_main_vs_total(figsize=(6.5, 3.2)):
    """Two bars for one input: S1 (acting alone) and ST (alone + every
    interaction it joins). The extra height of ST is the interaction part."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    s1, inter = 0.30, 0.12
    ax.bar(0, s1, width=0.5, color=PALETTE["bar_s1"], label="acting alone (S1)")
    ax.bar(1, s1, width=0.5, color=PALETTE["bar_s1"])
    ax.bar(1, inter, bottom=s1, width=0.5, color=PALETTE["interaction"],
           label="via interactions (ST − S1)")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["main effect\nS1", "total effect\nST"])
    ax.set_ylabel("share of variance")
    ax.set_ylim(0, (s1 + inter) * 1.3)
    ax.set_title("Main vs total: the gap is interaction", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 26. Concept: training vs held-out split
# ---------------------------------------------------------------------------
def plot_concept_train_test(figsize=(8, 2.0), n=40, frac_train=0.7):
    """Dots split into a training set (fit the surrogate) and a held-out test
    set (check it on data it never saw)."""
    _style()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=figsize)
    ntr = int(n * frac_train)
    xs = np.linspace(0.04, 0.96, n)
    ys = rng.uniform(0.35, 0.65, n)
    ax.scatter(xs[:ntr], ys[:ntr], s=45, color=PALETTE["primary"],
               edgecolor="white", label=f"training ({ntr}) — fit the surrogate")
    ax.scatter(xs[ntr:], ys[ntr:], s=45, color=PALETTE["secondary"],
               edgecolor="white", label=f"held-out test ({n-ntr}) — check it")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.legend(loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.25))
    fig.tight_layout()
    return fig


def show_image(path, title=None, figsize=(11, 5.5)):
    """Display a pre-made image (PNG) as a notebook figure — used for the
    static study-area map and the SAC-SMA structure schematic, which ship as
    image files in data/sacramento/."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(plt.imread(str(path)))
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


def _require_known(keys, name_to_col) -> None:
    """Friendly error for non-experts who mistype a parameter name."""
    unknown = [k for k in keys if k not in name_to_col]
    if unknown:
        raise ValueError(
            f"Unknown parameter name(s): {unknown}. "
            f"Choose from: {list(name_to_col)}"
        )


def _style() -> None:
    """Apply a consistent rcParams style. Call at the top of each plot."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.8,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


# ---------------------------------------------------------------------------
# 1. Workflow diagram
# ---------------------------------------------------------------------------
def plot_workflow_diagram(figsize=(10, 2.6)):
    """Generic surrogate + sensitivity workflow as a clean schematic."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    # Boxes are centred on x and extend +/-0.7, so the first/last boxes reach
    # x=-0.5 and x=9.9; pad the limits a touch so nothing is clipped.
    ax.set_xlim(-0.7, 10.1)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    boxes = [
        (0.2, "Uncertain\ninputs"),
        (2.0, "Expensive\nmodel"),
        (3.8, "Scalar\nQoI"),
        (5.6, "Surrogate\nmodel"),
        (7.4, "Validation"),
        (9.2, "Sensitivity\nanalysis"),
    ]
    for x, label in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.7, 0.8), 1.4, 1.0,
                boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor=PALETTE["primary"], facecolor=PALETTE["soft"],
            )
        )
        ax.text(x, 1.3, label, ha="center", va="center", fontsize=10)
    for x0, x1 in zip([b[0] for b in boxes[:-1]], [b[0] for b in boxes[1:]]):
        ax.add_patch(
            FancyArrowPatch(
                (x0 + 0.75, 1.3), (x1 - 0.75, 1.3),
                arrowstyle="-|>", mutation_scale=14,
                color=PALETTE["accent"], linewidth=1.2,
            )
        )
    ax.set_title("Surrogate-assisted sensitivity analysis: workflow", loc="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Toy response surface
# ---------------------------------------------------------------------------
def plot_toy_response_surface(
    response_fn, fixed_value=0.0, n_grid=60, figsize=(5.5, 4.5)
):
    """
    Heatmap of the toy response over (R, S) with the third dimension fixed.
    ``response_fn`` accepts an (n, 3) array.
    """
    _style()
    r = np.linspace(-1, 1, n_grid)
    s = np.linspace(-1, 1, n_grid)
    RR, SS = np.meshgrid(r, s)
    pts = np.column_stack([RR.ravel(), SS.ravel(), np.full(RR.size, fixed_value)])
    Z = response_fn(pts).reshape(RR.shape)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.contourf(RR, SS, Z, levels=20, cmap="RdBu_r")
    ax.contour(RR, SS, Z, levels=8, colors="k", linewidths=0.4, alpha=0.4)
    ax.set_xlabel("R  (rainfall factor)")
    ax.set_ylabel("S  (soil-storage factor)")
    ax.set_title(f"Toy response surface (D fixed at {fixed_value:+.2f})")
    fig.colorbar(im, ax=ax, shrink=0.85, label="response Y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Sample design
# ---------------------------------------------------------------------------
def plot_sample_design(X, bounds=None, figsize=(5.0, 4.5), title="Training samples (R, S)"):
    """Scatter of training samples in the first two input dimensions."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(X[:, 0], X[:, 1], s=42, color=PALETTE["secondary"],
               edgecolor="white", linewidth=0.8, zorder=3)
    if bounds is not None:
        lo, hi = bounds
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("R  (rainfall factor)")
    ax.set_ylabel("S  (soil-storage factor)")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Predicted vs true
# ---------------------------------------------------------------------------
def plot_surrogate_validation(y_true, y_pred, metrics=None,
                              title="Surrogate validation", figsize=(5.0, 4.5)):
    """Standard predicted-vs-true plot with 1:1 reference line."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["accent"], linewidth=1.0, label="1:1")
    ax.scatter(y_true, y_pred, s=22, alpha=0.7, color=PALETTE["primary"],
               edgecolor="white", linewidth=0.5)
    ax.set_xlabel("true output")
    ax.set_ylabel("surrogate prediction")
    if metrics is not None:
        ax.text(
            0.05, 0.95,
            f"RMSE = {metrics['rmse']:.3f}\nR² = {metrics['r2']:.3f}",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=10, bbox=dict(boxstyle="round", facecolor="white",
                                   edgecolor=PALETTE["grid"]),
        )
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Sobol bar chart
# ---------------------------------------------------------------------------
def plot_sobol_bars(
    sobol_df,
    title: str = "Sobol indices",
    figsize=(7.5, 4.5),
    max_params: int = 13,
):
    """
    Grouped bar chart of S1 (main) and ST (total) for each parameter.
    Expects the DataFrame produced by ``sensitivity_tools.sobol_dataframe``.
    """
    _style()
    df = sobol_df.head(max_params).iloc[::-1]   # most influential at top
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(df))
    h = 0.4
    ax.barh(y + h / 2, df["ST"], height=h, color=PALETTE["bar_st"], label="ST (total)")
    ax.barh(y - h / 2, df["S1"], height=h, color=PALETTE["bar_s1"], label="S1 (main)")
    ax.set_yticks(y)
    ax.set_yticklabels(df["parameter"])
    ax.set_xlabel("Sobol index")
    ax.set_xlim(0, max(0.05, df["ST"].max() * 1.15))
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Sacramento model diagram
# ---------------------------------------------------------------------------
def plot_sacramento_diagram(figsize=(9.5, 2.6)):
    """Plain-language SAC-SMA inputs → simulation → QoI diagram."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    # Blocks are centred on x and extend +/-0.95, so the first block reaches
    # x=-0.75; widen the limits so the left block is drawn in full.
    ax.set_xlim(-1.0, 10.1)
    ax.set_ylim(0, 2.6)
    ax.axis("off")

    blocks = [
        (0.2, 2.0, "Climate inputs\n(rainfall, PET)"),
        (0.2, 0.6, "13 SAC-SMA\nparameters"),
        (4.5, 1.3, "SAC-SMA\nrainfall–runoff\nsimulation"),
        (8.6, 1.3, "QoI\n(NSE)"),
    ]
    for x, y, label in blocks:
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.95, y - 0.5), 1.9, 1.0,
                boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor=PALETTE["primary"], facecolor=PALETTE["soft"],
            )
        )
        ax.text(x, y, label, ha="center", va="center", fontsize=9.5)

    # Arrows in: climate + params -> model
    ax.add_patch(FancyArrowPatch((1.2, 2.0), (3.55, 1.5),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=PALETTE["accent"], linewidth=1.2))
    ax.add_patch(FancyArrowPatch((1.2, 0.6), (3.55, 1.1),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=PALETTE["accent"], linewidth=1.2))
    ax.add_patch(FancyArrowPatch((5.45, 1.3), (7.65, 1.3),
                                 arrowstyle="-|>", mutation_scale=14,
                                 color=PALETTE["accent"], linewidth=1.2))
    ax.set_title("SAC-SMA case: from forcing + parameters to a scalar QoI", loc="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. Stability across sample sizes
# ---------------------------------------------------------------------------
def plot_stability_indices(
    sample_sizes: Sequence[int],
    indices_by_n: dict,
    param_names: Sequence[str],
    title: str = "Stability of total-order indices vs training size",
    figsize=(9.4, 4.5),
):
    """
    Line plot of ST per parameter across increasing training-sample sizes.

    Parameters
    ----------
    sample_sizes : list of int
    indices_by_n : {n: {'S1': np.ndarray, 'ST': np.ndarray, 'names': [...]}, ...}
    """
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ST_matrix = np.array([indices_by_n[n]["ST"] for n in sample_sizes])  # (n_sizes, d)
    # Sort parameters by their ST at the largest sample size
    order = np.argsort(ST_matrix[-1])[::-1]
    for k in order:
        ax.plot(
            sample_sizes, ST_matrix[:, k], marker="o", linewidth=1.6,
            label=param_names[k],
        )
    ax.set_xlabel("training sample size")
    ax.set_ylabel("ST (total Sobol index)")
    ax.set_title(title)
    # 13 series would smother an inside legend — park it outside, to the right.
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8,
              ncol=1, title="parameter", title_fontsize=9, frameon=False)
    fig.subplots_adjust(right=0.78)
    return fig


# ---------------------------------------------------------------------------
# 8. Water-quality transfer schematic
# ---------------------------------------------------------------------------
def plot_water_quality_transfer(figsize=(9.5, 3.4)):
    """A compact figure summarising what stays the same / what changes."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    same_items = [
        "uncertain parameters",
        "expensive model runs",
        "scalar / multiple QoIs",
        "surrogate construction",
        "validation",
        "sensitivity ranking",
        "stability checks",
    ]
    change_items = [
        "outputs are concentrations, loads, exceedance, indices",
        "parameters include reaction rates, settling, decay, loading",
        "runtime is often higher",
        "calibration / obs uncertainty matters more",
        "thresholds and non-linearities are stronger",
        "interpretation is policy-sensitive",
    ]

    def _box(x, y, w, h, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor=color, facecolor="white",
            )
        )

    _box(0.2, 0.2, 4.5, 3.0, PALETTE["primary"])
    _box(5.3, 0.2, 4.5, 3.0, PALETTE["secondary"])
    ax.text(2.45, 3.05, "What stays the same", ha="center", fontsize=11,
            color=PALETTE["primary"], fontweight="bold")
    ax.text(7.55, 3.05, "What changes for water quality", ha="center", fontsize=11,
            color=PALETTE["secondary"], fontweight="bold")

    for i, item in enumerate(same_items):
        ax.text(0.4, 2.7 - 0.35 * i, "• " + item, fontsize=9, va="top")
    for i, item in enumerate(change_items):
        ax.text(5.5, 2.7 - 0.35 * i, "• " + item, fontsize=9, va="top")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 9. Toy marginal effects (1-D slices) — builds intuition before the surface
# ---------------------------------------------------------------------------
def plot_marginal_effects(
    response_fn,
    param_names: Sequence[str],
    lower: Sequence[float],
    upper: Sequence[float],
    n_grid: int = 80,
    figsize=(9.5, 3.2),
):
    """One small line plot per input: sweep that input across its range with
    the others held at the mid-point. The steeper the line, the stronger the
    main effect — a visual preview of the Sobol bar chart to come."""
    _style()
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mid = 0.5 * (lower + upper)
    d = len(param_names)
    fig, axes = plt.subplots(1, d, figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)
    for j in range(d):
        xs = np.linspace(lower[j], upper[j], n_grid)
        pts = np.tile(mid, (n_grid, 1))
        pts[:, j] = xs
        ys = response_fn(pts)
        axes[j].plot(xs, ys, color=PALETTE["primary"], linewidth=2.2)
        axes[j].axhline(response_fn(mid[None, :])[0], color=PALETTE["accent"],
                        linewidth=0.8, linestyle="--")
        axes[j].set_title(param_names[j])
        axes[j].set_xlabel("input value")
    axes[0].set_ylabel("response Y")
    fig.suptitle("Main effects: sweep one input, freeze the rest",
                 fontsize=12, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 10. True vs surrogate response surface (what did the surrogate learn?)
# ---------------------------------------------------------------------------
def plot_surface_comparison(
    true_fn, predict_fn, fixed_value=0.0, n_grid=60, figsize=(11, 3.6),
):
    """Three panels over (R, S) with the 3rd input fixed: the true surface,
    the surrogate's surface, and their absolute error on a shared scale.
    Makes 'the surrogate is a faithful cheap stand-in' visible, not just R²."""
    _style()
    r = np.linspace(-1, 1, n_grid)
    s = np.linspace(-1, 1, n_grid)
    RR, SS = np.meshgrid(r, s)
    pts = np.column_stack([RR.ravel(), SS.ravel(), np.full(RR.size, fixed_value)])
    Z_true = true_fn(pts).reshape(RR.shape)
    Z_pred = np.asarray(predict_fn(pts)).reshape(RR.shape)
    err = np.abs(Z_true - Z_pred)

    vmin = float(min(Z_true.min(), Z_pred.min()))
    vmax = float(max(Z_true.max(), Z_pred.max()))
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, Z, ttl, cmap, vlim in (
        (axes[0], Z_true, "True function", "RdBu_r", (vmin, vmax)),
        (axes[1], Z_pred, "PCE surrogate", "RdBu_r", (vmin, vmax)),
        (axes[2], err, "|error|", "magma", (0, max(1e-9, err.max()))),
    ):
        im = ax.contourf(RR, SS, Z, levels=20, cmap=cmap,
                         vmin=vlim[0], vmax=vlim[1])
        ax.set_xlabel("R")
        ax.set_title(ttl)
        fig.colorbar(im, ax=ax, shrink=0.85)
    axes[0].set_ylabel("S")
    fig.suptitle(f"Surrogate vs truth (D fixed at {fixed_value:+.2f})",
                 fontsize=12, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 11. Training design overlaid on the true surface
# ---------------------------------------------------------------------------
def plot_design_on_surface(
    response_fn, X, fixed_value=0.0, n_grid=60, figsize=(5.5, 4.5),
    title="40 runs on the response surface",
):
    """The contour of the true surface with the (few) training points on top —
    shows just how sparsely we are sampling the input space."""
    _style()
    r = np.linspace(-1, 1, n_grid)
    s = np.linspace(-1, 1, n_grid)
    RR, SS = np.meshgrid(r, s)
    pts = np.column_stack([RR.ravel(), SS.ravel(), np.full(RR.size, fixed_value)])
    Z = response_fn(pts).reshape(RR.shape)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.contourf(RR, SS, Z, levels=20, cmap="RdBu_r", alpha=0.85)
    ax.scatter(X[:, 0], X[:, 1], s=44, color="k", edgecolor="white",
               linewidth=0.9, zorder=3, label=f"{len(X)} training runs")
    ax.set_xlabel("R  (rainfall factor)")
    ax.set_ylabel("S  (soil-storage factor)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85, label="response Y")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 12. Output distribution (e.g. NSE histogram) — explore before modelling
# ---------------------------------------------------------------------------
def plot_output_distribution(
    y, xlabel="QoI", title="Distribution of the QoI", figsize=(5.5, 3.8),
):
    """Histogram of the scalar output across the sampled designs."""
    _style()
    y = np.asarray(y).ravel()
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(y, bins=30, color=PALETTE["soft"], edgecolor=PALETTE["primary"],
            linewidth=0.8)
    ax.axvline(float(np.mean(y)), color=PALETTE["secondary"], linewidth=1.6,
               label=f"mean = {np.mean(y):.2f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title)
    # NSE mass sits on the right, so keep the legend clear of it (top-left).
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 13. Drivers scatter: QoI vs a few chosen parameters (small multiples)
# ---------------------------------------------------------------------------
def plot_drivers_scatter(
    X, y, param_names: Sequence[str], keys: Sequence[str],
    figsize=(10, 3.2), ylabel="NSE",
):
    """Scatter of the QoI against each chosen parameter. Influential parameters
    show a visible trend; non-influential ones look like a shapeless cloud."""
    _style()
    name_to_col = {n: i for i, n in enumerate(param_names)}
    _require_known(keys, name_to_col)
    k = len(keys)
    fig, axes = plt.subplots(1, k, figsize=figsize, sharey=True)
    axes = np.atleast_1d(axes)
    y = np.asarray(y).ravel()
    for ax, key in zip(axes, keys):
        col = name_to_col[key]
        ax.scatter(X[:, col], y, s=14, alpha=0.5, color=PALETTE["primary"],
                   edgecolor="none")
        ax.set_xlabel(key)
    axes[0].set_ylabel(ylabel)
    fig.suptitle("Does the QoI move with the parameter?",
                 fontsize=12, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 14. Two-parameter interaction surface from the surrogate
# ---------------------------------------------------------------------------
def plot_interaction_surface(
    predict_fn, bounds, param_names: Sequence[str], key_x: str, key_y: str,
    n_grid=50, figsize=(5.8, 4.6),
):
    """Predicted QoI over two parameters (all others frozen at their mid-range).
    Curved, non-parallel contours are the visual signature of an interaction —
    the concrete picture behind a large ST - S1 gap."""
    _style()
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    mid = 0.5 * (lo + hi)
    name_to_col = {n: i for i, n in enumerate(param_names)}
    _require_known([key_x, key_y], name_to_col)
    cx, cy = name_to_col[key_x], name_to_col[key_y]
    gx = np.linspace(lo[cx], hi[cx], n_grid)
    gy = np.linspace(lo[cy], hi[cy], n_grid)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.tile(mid, (GX.size, 1))
    pts[:, cx] = GX.ravel()
    pts[:, cy] = GY.ravel()
    Z = np.asarray(predict_fn(pts)).reshape(GX.shape)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.contourf(GX, GY, Z, levels=20, cmap="viridis")
    ax.contour(GX, GY, Z, levels=8, colors="white", linewidths=0.5, alpha=0.6)
    ax.set_xlabel(key_x)
    ax.set_ylabel(key_y)
    ax.set_title(f"Predicted QoI over {key_x} × {key_y}\n(others fixed at mid-range)")
    fig.colorbar(im, ax=ax, shrink=0.85, label="predicted QoI")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 15. Learning curve: validation R^2 vs number of training runs
# ---------------------------------------------------------------------------
def plot_learning_curve(
    sizes, r2, target=0.9, figsize=(5.8, 4.0),
    title="How many runs do you need?",
):
    """R^2 against training-set size, with a 'good enough' reference line."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(sizes, r2, marker="o", linewidth=2.0, color=PALETTE["primary"])
    ax.axhline(target, linestyle="--", linewidth=1.0, color=PALETTE["secondary"],
               label=f"R² = {target:g}")
    ax.set_xlabel("number of training runs")
    ax.set_ylabel("validation R²")
    ax.set_ylim(min(0.0, min(r2) - 0.05), 1.02)
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 16. Degree sweep: validation R^2 vs PCE degree (with basis size)
# ---------------------------------------------------------------------------
def plot_degree_sweep(
    degrees, r2, n_basis=None, figsize=(5.8, 4.0),
    title="Effect of PCE degree",
):
    """R^2 versus polynomial degree; annotate the candidate-basis size."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(degrees, r2, marker="o", linewidth=2.0, color=PALETTE["primary"])
    if n_basis is not None:
        for d, y, nb in zip(degrees, r2, n_basis):
            ax.annotate(f"{nb} terms", (d, y), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8,
                        color=PALETTE["accent"])
    ax.set_xlabel("PCE degree")
    ax.set_ylabel("validation R²")
    ax.set_xticks(list(degrees))
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 17. Sobol bars with bootstrap confidence intervals
# ---------------------------------------------------------------------------
def plot_sobol_with_ci(
    boot_df, max_params: int = 8, figsize=(7.5, 4.5),
    title="Total-order Sobol indices with bootstrap 90% intervals",
):
    """Horizontal ST bars with 5th-95th percentile error bars from the
    bootstrap. Overlapping bars = a ranking we should not over-trust."""
    _style()
    df = boot_df.head(max_params).iloc[::-1]
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(df))
    lo = (df["ST_mean"] - df["ST_lo"]).clip(lower=0)
    hi = (df["ST_hi"] - df["ST_mean"]).clip(lower=0)
    ax.barh(y, df["ST_mean"], height=0.6, color=PALETTE["bar_st"],
            xerr=[lo, hi], error_kw=dict(ecolor=PALETTE["secondary"], lw=1.4,
                                         capsize=3))
    ax.set_yticks(y)
    ax.set_yticklabels(df["parameter"])
    ax.set_xlabel("ST (total Sobol index)")
    ax.set_xlim(0, max(0.05, float(df["ST_hi"].max()) * 1.1))
    ax.set_title(title)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 18. Water-quality concentration time series with exceedance threshold
# ---------------------------------------------------------------------------
def plot_concentration_series(
    series, threshold, figsize=(8.0, 3.6),
    title="One year of simulated in-stream concentration",
    ylabel="concentration",
):
    """Daily concentration with the regulatory threshold drawn in, and the
    exceedance days shaded — the picture behind the 'exceedance frequency' QoI."""
    _style()
    series = np.asarray(series).ravel()
    days = np.arange(len(series))
    exceed = series > threshold
    frac = float(np.mean(exceed))
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(days, series, color=PALETTE["primary"], linewidth=1.6)
    ax.axhline(threshold, color=PALETTE["secondary"], linewidth=1.4,
               label=f"threshold = {threshold:g}")
    ax.fill_between(days, threshold, series, where=exceed,
                    color=PALETTE["secondary"], alpha=0.25,
                    label=f"exceedance days = {frac*100:.0f}% of year")
    ax.set_xlabel("day of year")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, len(series) - 1)
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 19. Gingera hydrograph: observed vs simulated streamflow + rainfall
# ---------------------------------------------------------------------------
def plot_gingera_hydrograph(
    dates, rain, obs, sim, nse=None, figsize=(10, 5),
    title="Gingera (Cotter R.) — observed vs simulated streamflow",
):
    """Two stacked panels on a shared time axis: rainfall (top, drawn downward)
    and observed vs simulated flow (bottom). The 'what a good NSE looks like'
    picture, from the real model run for the best parameter set."""
    _style()
    dates = np.asarray(dates)
    rain = np.asarray(rain, dtype=float)
    fig, (axr, axq) = plt.subplots(
        2, 1, figsize=figsize, sharex=True,
        gridspec_kw={"height_ratios": [1, 3]}, constrained_layout=True)
    # Rainfall hangs from the top, but with headroom so it never looks clipped:
    mp = float(np.nanmax(rain)) if rain.size and np.isfinite(np.nanmax(rain)) else 1.0
    axr.bar(dates, rain, width=1.0, color=PALETTE["primary"], linewidth=0)
    axr.set_ylim(mp * 1.12, -mp * 0.10)      # 0 near the top, gap above; bars point down
    axr.set_ylabel("rain\n(mm/day)")
    axr.grid(True, axis="y")
    axq.plot(dates, obs, color="black", linewidth=1.0, label="observed")
    axq.plot(dates, sim, color=PALETTE["secondary"], linewidth=1.0, alpha=0.85,
             label="simulated (best params)")
    axq.set_ylabel("streamflow\n(mm/day)")
    axq.set_xlabel("date")
    axq.legend(loc="upper right", fontsize=9)
    if nse is not None:
        axq.text(0.01, 0.95, f"NSE = {nse:.2f}", transform=axq.transAxes,
                 va="top", ha="left", fontsize=10,
                 bbox=dict(boxstyle="round", facecolor="white",
                           edgecolor=PALETTE["grid"]))
    axr.set_title(title, loc="left")
    return fig


# ---------------------------------------------------------------------------
# 20. SAC-SMA conceptual structure (what the 13 parameters control)
# ---------------------------------------------------------------------------
def plot_sacramento_structure(figsize=(11.5, 6.6)):
    """Teaching schematic of the SAC-SMA stores/fluxes with all 13 parameters
    labelled where they act. Flows run top-to-bottom into the channel in three
    clear lanes — impervious 'fast runoff' on the left (highlighted, because
    ADIMP dominates NSE here), percolation/baseflow down the centre, interflow
    down the right. Arrows are orthogonal and labels sit on white so nothing
    overlaps."""
    _style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 10)
    ax.axis("off")
    acc, pri, sec, soft, hl = (PALETTE["accent"], PALETTE["primary"],
                               PALETTE["secondary"], PALETTE["soft"], "#f3d9d8")

    def box(x, y, w, h, label, edge, fc, fs=9):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                     boxstyle="round,pad=0.05", linewidth=1.6,
                     edgecolor=edge, facecolor=fc))
        ax.text(x, y, label, ha="center", va="center", fontsize=fs)

    def varrow(x, y0, y1, color=acc):
        ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                     mutation_scale=15, color=color, linewidth=1.6))

    def harrow(x0, x1, y, color=acc):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                     mutation_scale=15, color=color, linewidth=1.6))

    def label(x, y, text, color=acc, ha="center"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=8, color=color,
                style="italic",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.92))

    # ---- boxes ----
    box(6.0, 9.3, 2.4, 0.7, "Rainfall  P", pri, "white")
    box(2.1, 6.7, 3.0, 1.2,
        "Impervious area\nPCTIM (fixed) · ADIMP (variable)", sec, hl)
    box(6.0, 6.8, 3.4, 1.4,
        "UPPER ZONE\ntension UZTWM · free UZFWM\ninterflow recession UZK", pri, soft)
    box(6.0, 4.1, 3.4, 1.5,
        "LOWER ZONE\ntension LZTWM\nsupplemental LZFSM (→ LZSK)\nprimary LZFPM (→ LZPK)",
        pri, soft)
    box(4.6, 1.3, 7.4, 0.8,
        "Simulated streamflow Q  =  surface runoff + interflow + baseflow",
        pri, "white")
    box(10.5, 3.0, 2.6, 0.9, "Observed streamflow\n(stream gauge)", pri, "white")
    box(10.5, 1.3, 2.6, 0.9, "QoI: NSE\n(goodness-of-fit)", sec, hl)

    # ---- flows (orthogonal lanes) ----
    varrow(6.0, 8.95, 7.5)                                  # P -> Upper
    label(6.0, 8.2, "rainfall")
    ax.add_patch(FancyArrowPatch((5.0, 9.15), (2.6, 7.32), arrowstyle="-|>",
                 mutation_scale=15, color=acc, linewidth=1.6))   # P -> Impervious
    label(3.2, 8.45, "impervious\nfraction")
    varrow(2.1, 6.1, 1.72, sec)                             # Impervious -> channel (fast)
    label(2.45, 3.9, "surface\nrunoff (fast)", sec, ha="left")
    varrow(6.0, 6.1, 4.88)                                  # Upper -> Lower
    label(6.0, 5.49, "percolation:  ZPERC, REXP, PFREE")
    varrow(6.0, 3.35, 1.72)                                 # Lower -> channel
    label(6.0, 2.55, "baseflow (LZSK, LZPK)")
    ax.plot([7.7, 8.0], [6.6, 6.6], color=acc, linewidth=1.6)   # Upper -> interflow lane
    varrow(8.0, 6.6, 1.72)                                  # interflow -> channel
    label(8.15, 4.1, "interflow\n(UZK)", ha="left")
    harrow(8.32, 9.18, 1.3)                                 # simulated Q -> NSE
    varrow(10.5, 2.52, 1.78)                                # observed Q -> NSE
    label(4.6, 0.45, "NSE compares simulated vs observed flow:   "
                     "1 - Σ(sim-obs)² / Σ(obs-mean)²", ha="center")

    ax.text(0.02, 0.96,
            "Evaporation (driven by PET, E) depletes the tension stores.",
            transform=ax.transAxes, fontsize=8, style="italic", color=acc)
    ax.set_title("SAC-SMA structure: where the 13 parameters act "
                 "(impervious 'fast runoff' path highlighted)",
                 loc="left", fontsize=12)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 22. Pretty tables — a clean, projector-readable Styler for DataFrames
# ---------------------------------------------------------------------------
def style_table(df, gradient=None, precision=3, hide_index=True, caption=None):
    """Return a pandas Styler that renders ``df`` as a clean, readable table:
    coloured header bar, zebra striping, tidy number formatting, and an optional
    light-blue gradient on the columns named in ``gradient`` (to draw the eye to
    the key numbers, e.g. ST). Use in a notebook cell as the last expression so
    the styled table renders inline.

    Parameters
    ----------
    df : pandas.DataFrame
    gradient : list[str] | None   columns to shade by value (e.g. ["S1", "ST"])
    precision : int | None        decimals for float columns (None = leave as-is)
    hide_index : bool             drop the row index (usually noise for these)
    caption : str | None          optional caption shown above the table
    """
    sty = df.style
    if hide_index:
        # pandas >= 1.4 uses .hide(axis="index"); fall back for older versions.
        try:
            sty = sty.hide(axis="index")
        except (TypeError, AttributeError):       # pragma: no cover
            sty = sty.hide_index()
    if precision is not None:
        num_cols = df.select_dtypes("number").columns
        sty = sty.format({c: f"{{:.{precision}f}}" for c in num_cols})
    sty = sty.set_table_styles([
        {"selector": "", "props": [("border-collapse", "collapse"),
                                   ("font-size", "13px"),
                                   ("font-family", "system-ui, sans-serif")]},
        {"selector": "th", "props": [("background-color", PALETTE["primary"]),
                                     ("color", "white"), ("font-weight", "600"),
                                     ("text-align", "left"),
                                     ("padding", "6px 12px")]},
        {"selector": "td", "props": [("padding", "5px 12px"),
                                     ("border-bottom", "1px solid #e8edf4")]},
        {"selector": "tr:nth-child(even) td",
         "props": [("background-color", "#f3f6fb")]},
        {"selector": "tr:hover td",
         "props": [("background-color", "#e7f0fb")]},
    ])
    if gradient:
        cols = [c for c in gradient if c in df.columns]
        if cols:
            sty = sty.background_gradient(subset=cols, cmap="Blues")
    if caption:
        sty = sty.set_caption(caption).set_table_styles(
            [{"selector": "caption",
              "props": [("caption-side", "top"), ("font-weight", "600"),
                        ("color", PALETTE["primary"]), ("padding", "4px 0")]}],
            overwrite=False)
    return sty


# ---------------------------------------------------------------------------
# 23. Data provenance: the one-time, OFFLINE routine that made the SAC CSVs
# ---------------------------------------------------------------------------
def plot_data_provenance(figsize=(11.5, 5.3)):
    """Schematic of the real SAC-SMA data: TWO designs, both run once OFFLINE in
    R. Lane A (cheap, ~2,000 runs) is the space-filling design the notebook
    BUILDS the surrogate from; lane B (~15,000 runs, the Saltelli design) is run
    once only as the direct ground-truth for the Section-10 cross-check. Makes
    the ~7x saving and the two roles explicit."""
    _style()
    pri, sec, soft, acc = (PALETTE["primary"], PALETTE["secondary"],
                           PALETTE["soft"], PALETTE["accent"])
    redsoft = "#f7e3e2"
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 13); ax.set_ylim(0, 7); ax.axis("off")

    _cbox(ax, 1.55, 3.45, 2.4, 1.3, "13 parameter\nranges", pri, "white", 9)

    yA, yB = 5.15, 1.75
    # ---- lane A: the cheap path the notebook builds from ----
    _cbox(ax, 4.7, yA, 2.5, 1.25, "A · space-filling\ndesign — 2,048 runs", pri, soft, 8.3)
    _cbox(ax, 7.6, yA, 2.4, 1.25, "run SAC-SMA (R)\n→ NSE per run", pri, soft, 8.3)
    _cbox(ax, 10.6, yA, 2.7, 1.4, "fit + validate the\nsurrogate (1,536) →\nSobol (analytic)",
          pri, "#dbe8f7", 8.3)
    for x0, x1 in [(5.95, 6.4), (8.8, 9.25)]:
        _carrow(ax, (x0, yA), (x1, yA))
    ax.text(4.7, yA + 0.95, "USED TO BUILD — the cheap path",
            ha="center", fontsize=9, fontweight="bold", color=pri)

    # ---- lane B: the expensive reference, run once ----
    _cbox(ax, 4.7, yB, 2.5, 1.25, "B · Saltelli design\n15,360 runs  (≈ 7×)", sec, redsoft, 8.3)
    _cbox(ax, 7.6, yB, 2.4, 1.25, "run SAC-SMA (R)\n→ NSE per run", sec, redsoft, 8.3)
    _cbox(ax, 10.6, yB, 2.7, 1.4, "direct Sobol indices\n= ground-truth\ncheck (§10)",
          sec, redsoft, 8.3)
    for x0, x1 in [(5.95, 6.4), (8.8, 9.25)]:
        _carrow(ax, (x0, yB), (x1, yB))
    ax.text(4.7, yB - 0.95, "USED TO CHECK — once, as ground truth",
            ha="center", fontsize=9, fontweight="bold", color=sec)

    # branch from the shared ranges box
    _carrow(ax, (2.78, 3.75), (3.42, yA - 0.15))
    _carrow(ax, (2.78, 3.15), (3.42, yB + 0.15))
    # compare A vs B (the cross-check)
    ax.annotate("", xy=(10.6, yB + 0.72), xytext=(10.6, yA - 0.72),
                arrowprops=dict(arrowstyle="<->", color=acc, lw=1.4))
    ax.text(12.35, 3.45, "cross-\ncheck", ha="center", va="center",
            fontsize=8.5, color=acc, style="italic")

    ax.text(6.5, 0.25, "All offline in R (the slow part). The notebook BUILDS from "
            "the small design A; B is run once only, to confirm A. "
            "If your model were in Python you'd do A live here.",
            ha="center", fontsize=8.5, style="italic", color=acc)
    ax.set_title("Where the Sacramento data come from — two designs, run once in R",
                 loc="left", fontsize=12)
    fig.tight_layout()
    return fig
