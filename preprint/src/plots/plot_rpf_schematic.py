# -*- coding: utf-8 -*-
"""
Data-driven version of the search-process figure (1D search over the RPF bandwidth c)
====================================================================
Reproduces the **same layout** as `plot_schematic.py` (the data-independent
conceptual figure) using the actual RPF estimation data. The RPF search is a
one-dimensional problem over the bandwidth multiplier c of the regularization
kernel, so it fits the conceptual layout of "x axis = one-dimensional
hyperparameter Phi, y axis = score" directly.

Layout: 3 rows (RW / Lorenz-63 / Lorenz-96) x 3 columns (progress of the search
rounds: coarse -> fine -> converged).

  x axis c = bandwidth multiplier (h = c h_opt). The range is fixed across all
        rows and columns and contains the initial region [0.01, 2.0], so that
        the funnelling of the search region into a sliver as the rounds
        progress is visible.
  y axis = reference logZ at n=N, on an independent scale per row (model).

  Elements of each panel:
    - dashed line + band: the grid reference curve logZ(c) as the **mean over
                5 seeds, +/- 1 s.d.** This is the "expensively computed
                reference objective" playing the role of S_inf in the
                conceptual figure; being real data, it is a fixed curve.
                grid-best (of the mean) is marked with P.
    - gold band: the search region D_k = [c_lo, c_hi] of that round, which
                shrinks as the rounds progress.
    - rug at the bottom: the c positions of the M=16 candidates evaluated in
                that round, with the round winner emphasized.
      Note: the screening score l_sh of a candidate accumulates only up to the
                time it was discarded, so it is not comparable across
                candidates. It is therefore not used on the y axis, and only
                the c positions are shown as a rug.
    - star + vertical dotted line: ref_logZ, the incumbent at that round
                re-evaluated honestly at n=N.

  Arrows between columns: on an improvement the region shrinks by gamma. Every
             round shown here is in the shrinking phase. When improvement
             stops the region expands by psi, and the band widens again in the
             later rounds, but this figure shows the shrinking phase because
             its purpose is the coarse-to-fine convergence.

Note on the fairness of the comparison: the grid is a 5-seed mean while the
proposed incumbent is a single-seed evaluation at n=N. On L96 the incumbent
star lies above the grid mean band, but that gap includes the difference
between a single run and a 5-seed mean, so it is not a direct comparison. This
is stated explicitly in the legend and the caption.

Output: Results/plots/fig_rpf_schematic.png
Requires: grid_search/rpf_grid_sweep_{key}_mean.csv (or rpf_grid_{key}_seed0.csv if absent),
      rpf_{key}_rounds.csv, rpf_{key}_summary.csv
Run with `python -m plots.plot_rpf_schematic` or by running this file directly.
"""
import numpy as np
import pandas as pd

from system_models import ROOT, MODELS

RESULTS = ROOT / "Results"
GRID_DIR = RESULTS / "grid_search"
PLOTS = RESULTS / "plots"

# --- Font sizes (consistent with plot_schematic.py and figures.py) ---
SUP_FS = 20
ROW_FS = 15
PANEL_FS = 14
LABEL_FS = 14
TICK_FS = 11
LEG_FS = 12.5
ANNO_FS = 12

# --- Colors (shared with plot_schematic.py) ---
C_TARGET = "#9aa0a6"   # grid reference curve (5-seed mean; the expensive reference objective, playing the role of S_inf)
C_BAND = "#f2c14e"     # search region D_k
C_CAND = "#d1495b"     # candidate c
C_WIN = "#7a1fa2"      # the round-winning candidate
C_INC = "#c44e00"      # incumbent
C_GBEST = "cyan"       # grid-best (of the mean)

# rounds shown for each model (coarse -> fine -> converged: three stages of the funnelling search region)
ROUNDS_TO_SHOW = {"rw": [0, 1, 2], "l63": [0, 2, 3], "l96": [0, 1, 2]}
KEYS = ["rw", "l63", "l96"]

XMAX = 3.05            # shared upper limit on c, matching the full grid range 0-3 of fig3
XMIN = -0.05


def _load_reference(key):
    """Return the grid reference curve, preferring the 5-seed mean (with std and the mean grid-best)."""
    mean_csv = GRID_DIR / f"rpf_grid_sweep_{key}_mean.csv"
    if mean_csv.exists():
        g = pd.read_csv(mean_csv).sort_values("c").reset_index(drop=True)
        return (g["c"].to_numpy(), g["logZ_mean"].to_numpy(),
                g["logZ_std"].to_numpy(), g["is_mean_grid_best"].to_numpy(),
                "5-seed mean")
    g = pd.read_csv(RESULTS / f"rpf_grid_{key}_seed0.csv").sort_values("c").reset_index(drop=True)
    best = g["is_grid_best"].to_numpy() if "is_grid_best" in g else \
        (g["logZ"].to_numpy() == g["logZ"].max())
    return (g["c"].to_numpy(), g["logZ"].to_numpy(),
            np.full(len(g), np.nan), best, "single seed")


def _row_ylim(c, mu, std, inc_logz):
    """Shared y range for one row (model).

    Leaves margins around the curve +/- std and the incumbent within the
    displayed c range.
    """
    m = c <= XMAX
    lo_curve = np.nanmin(mu[m] - np.nan_to_num(std[m]))
    hi_curve = np.nanmax(mu[m] + np.nan_to_num(std[m]))
    lo = min(lo_curve, inc_logz)
    hi = max(hi_curve, inc_logz)
    span = hi - lo
    # leave extra room at the bottom for the rug and at the top for the incumbent star
    return lo - 0.22 * span, hi + 0.16 * span


def _draw_panel(ax, key, k, ref, rounds, summ, ylim, first_col, first_row):
    c, mu, std, is_best, ref_label = ref
    lo_y, hi_y = ylim

    m = c <= XMAX
    # grid reference (5-seed mean +/- 1 s.d.): the reference objective playing the role of S_inf
    if np.isfinite(std[m]).any():
        ax.fill_between(c[m], mu[m] - std[m], mu[m] + std[m], color=C_TARGET,
                        alpha=0.22, zorder=1, lw=0,
                        label=r"grid reference $\pm1$ s.d. (5-seed)")
    ax.plot(c[m], mu[m], ls=(0, (5, 3)), lw=2.0, marker="o", ms=4.5,
            color=C_TARGET, zorder=3,
            label=r"grid reference $\log Z(c)$ ($n{=}N$)")
    # grid-best (of the mean)
    if is_best.any():
        gi = int(np.argmax(is_best))
        ax.scatter([c[gi]], [mu[gi]], marker="P", s=170, c=C_GBEST, edgecolor="k",
                   lw=1.0, zorder=5, label="grid-best (5-seed mean)")

    # search region D_k of that round
    rrow = rounds[rounds["round"] == k].iloc[0]
    c_lo, c_hi = float(rrow["c_lo"]), float(rrow["c_hi"])
    ax.axvspan(c_lo, c_hi, color=C_BAND, alpha=0.32, zorder=2,
               label=r"search domain $\mathcal{D}_k$")

    # rug of the candidate c values at the bottom, with the round winner emphasized; only the position is shown, since l_sh accumulates over a partial horizon and is not comparable
    y_rug = lo_y + 0.06 * (hi_y - lo_y)
    s = summ[summ["round"] == k]
    win_mask = s["is_round_winner"].to_numpy(dtype=bool)
    cc = s["c"].to_numpy()
    ax.scatter(cc[~win_mask], np.full((~win_mask).sum(), y_rug), marker="|", s=180,
               linewidths=1.6, color=C_CAND, zorder=4,
               label=r"candidates ($M{=}16$, screened)")
    if win_mask.any():
        ax.scatter(cc[win_mask], [y_rug], marker="v", s=70, color=C_WIN,
                   edgecolor="white", lw=0.8, zorder=6, label="round winner")

    # incumbent at that round, honestly re-evaluated at n=N
    inc_c, inc_logz = float(rrow["inc_c"]), float(rrow["ref_logZ"])
    ax.axvline(inc_c, ls=":", lw=1.7, color=C_INC, zorder=4)
    ax.scatter([inc_c], [inc_logz], marker="*", s=300, facecolor=C_INC,
               edgecolor="white", lw=1.2, zorder=7,
               label=r"current best $\widehat{c}$ ($n{=}N$, single seed)")

    ax.set_title(rf"round $k={k}$:  $\mathcal{{D}}_k=[{c_lo:.2g},\,{c_hi:.2g}]$",
                 fontsize=PANEL_FS)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(lo_y, hi_y)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(alpha=0.25, zorder=0)
    if first_col:
        ax.set_ylabel(r"reference $\log Z(c)$", fontsize=LABEL_FS)


def make_rpf_schematic():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

    PLOTS.mkdir(parents=True, exist_ok=True)
    keys = [k for k in KEYS if (RESULTS / f"rpf_{k}_rounds.csv").exists()]
    ncol = 3

    fig, axes = plt.subplots(len(keys), ncol, figsize=(15.5, 3.6 * len(keys)),
                             sharex=True, sharey="row")
    if len(keys) == 1:
        axes = axes[None, :]
    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.14,
                        hspace=0.72, wspace=0.07)

    for ri, key in enumerate(keys):
        ref = _load_reference(key)
        rounds = pd.read_csv(RESULTS / f"rpf_{key}_rounds.csv")
        summ = pd.read_csv(RESULTS / f"rpf_{key}_summary.csv")
        c, mu, std, is_best, _ = ref
        inc_final = float(rounds.iloc[-1]["ref_logZ"])
        ylim = _row_ylim(c, mu, std, inc_final)
        show = ROUNDS_TO_SHOW.get(key, list(rounds["round"])[:ncol])
        for ci, k in enumerate(show):
            _draw_panel(axes[ri][ci], key, k, ref, rounds, summ, ylim,
                        first_col=(ci == 0), first_row=(ri == 0))
        # x label on the bottom row only
        for ci in range(ncol):
            if ri == len(keys) - 1:
                axes[ri][ci].set_xlabel(
                    r"bandwidth multiplier $c$   ($h = c\,h_{\rm opt}$)",
                    fontsize=LABEL_FS)

        # row title (model name), placed well above the panel titles
        y_top = axes[ri][0].get_position().y1
        fig.text(0.5, y_top + 0.036,
                 rf"{MODELS[key]().name}: coarse screening $\rightarrow$ "
                 rf"refine $\rightarrow$ converge",
                 ha="center", va="bottom", fontsize=ROW_FS, weight="bold",
                 color="#222222")

        # transition arrows between columns, showing the shrinking; no text label, since the narrowing band already says it
        for ci in (0, 1):
            a0, a1 = axes[ri][ci], axes[ri][ci + 1]
            p0, p1 = a0.get_position(), a1.get_position()
            y = (p0.y0 + p0.y1) / 2.0
            arr = FancyArrowPatch((p0.x1 + 0.002, y), (p1.x0 - 0.002, y),
                                  transform=fig.transFigure, arrowstyle="-|>",
                                  mutation_scale=16, lw=1.8, color="#444444")
            fig.patches.append(arr)

    # shared legend, with duplicates removed
    handles, labels = [], []
    for ax_row in axes:
        for ax in ax_row:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in labels:
                    handles.append(h)
                    labels.append(l)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=4, fontsize=LEG_FS, framealpha=0.9, handletextpad=0.5,
               columnspacing=1.4)

    fig.suptitle("Proposed search on real RPF-bandwidth data: coarse screening "
                 "at small $n$ to fine comparison at large $n$", fontsize=SUP_FS,
                 y=0.975)

    out = PLOTS / "fig_rpf_schematic.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    make_rpf_schematic()
