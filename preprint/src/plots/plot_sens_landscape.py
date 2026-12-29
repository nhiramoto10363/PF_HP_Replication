# -*- coding: utf-8 -*-
"""Appendix figure: the gamma/psi sensitivity results overlaid on the
Figure 1 style logZ landscape.

The background is the same seed-averaged grid logZ landscape as Figure 1
(make_fig1_simple). The incumbents of the runs over the (gamma, psi, seed)
grid are scattered on top, colored by gamma and marked by psi. grid-best (P,
cyan) and the incumbent of the main experiment (star, red) are shown as well,
making it visible that the selection clusters near the optimum however the
refinement factors are chosen.

Output: Results/plots/fig_sens_landscape.png (noise-scale task only, since
        the landscape has to be two-dimensional)
Requires: Results/grid_search/grid_sweep_{key}_mean.csv,
      Results/sensitivity/sens_zoom_{key}.csv, and
      Results/mf_search_{key}_rounds.csv for the main-experiment incumbent,
      which is omitted if absent
"""
import os

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from system_models import ROOT, MODELS
from plots.figures import (load_grid, draw_scaled_landscape, scaled_panel_title,
                           shared_cbar, shared_axis_labels,
                           TITLE_FS, PANEL_FS, LABEL_FS, TICK_FS, CBAR_FS, LEG_FS)

RESULTS = ROOT / "Results"
PLOTS = RESULTS / "plots"
SENS = RESULTS / "sensitivity"

# gamma sets the color and psi the marker (matching the legend of plot_sensitivity.py)
GCOL = {0.3: "#1f3b8b", 0.5: "#d23c6a", 0.7: "#e6c92e"}
PMRK = {1.5: "o", 2.0: "s", 3.0: "^"}


def make_fig_sens_landscape(keys=("rw", "l63", "l96"), vmin_pct=35):
    PLOTS.mkdir(parents=True, exist_ok=True)
    keys = [k for k in keys if (SENS / f"sens_zoom_{k}.csv").exists()
            and (RESULTS / "grid_search" / f"grid_sweep_{k}_mean.csv").exists()]
    if not keys:
        print("  skip: no sensitivity / grid result")
        return

    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.9))
    if len(keys) == 1:
        axes = [axes]

    grid_label = "single seed"
    pcm = None
    for ax, key in zip(axes, keys):
        model = MODELS[key]()
        grid, grid_label = load_grid(key)
        sv = np.sort(grid["sys"].unique())
        ov = np.sort(grid["obs"].unique())
        Z = (grid.pivot(index="obs", columns="sys", values="logZ")
             .reindex(index=ov, columns=sv).to_numpy())
        # normalize to 0-1 within the panel, so that one colorbar at the right edge suffices
        pcm, vmin, vmax = draw_scaled_landscape(ax, sv, ov, Z, vmin_pct)

        # grid-best (P, cyan)
        gb = grid[grid["is_best"]].iloc[0]
        ax.scatter([gb["sys"]], [gb["obs"]], marker="P", s=240, c="cyan",
                   edgecolor="k", zorder=6)

        # scatter the sensitivity incumbents, colored by gamma and marked by psi
        sens = pd.read_csv(SENS / f"sens_zoom_{key}.csv")
        for _, r in sens.iterrows():
            ax.scatter([r["inc_sys"]], [r["inc_obs"]],
                       marker=PMRK.get(round(r["expand"], 3), "o"),
                       s=70, c=GCOL.get(round(r["gamma"], 3), "gray"),
                       edgecolor="k", linewidth=0.4, alpha=0.85, zorder=4)

        # incumbent of the main experiment (star, red)
        rf = RESULTS / f"mf_search_{key}_rounds.csv"
        if rf.exists():
            inc = pd.read_csv(rf).iloc[-1]
            ax.scatter([inc["inc_sys"]], [inc["inc_obs"]], marker="*", s=360,
                       c="red", edgecolor="k", zorder=7)

        # display range: contains the grid region and all the incumbents
        xs = np.r_[sv, sens["inc_sys"].to_numpy()]
        ys = np.r_[ov, sens["inc_obs"].to_numpy()]
        mx, my = 0.02 * (xs.max() - xs.min()), 0.02 * (ys.max() - ys.min())
        ax.set_xlim(min(sv.min(), xs.min()) - mx, max(sv.max(), xs.max()) + mx)
        ax.set_ylim(min(ov.min(), ys.min()) - my, max(ov.max(), ys.max()) + my)
        # axis labels are placed once at the bottom and once at the left edge, not per panel
        ax.set_title(scaled_panel_title(model.name, vmin, vmax), fontsize=PANEL_FS)
        ax.tick_params(labelsize=TICK_FS)

    fig.suptitle(r"Refinement-factor sensitivity: selected configurations over the grid logZ landscape",
                 y=1.00, fontsize=TITLE_FS)
    bot, top = 0.20, 0.92
    fig.tight_layout(rect=(0.035, bot, 0.89, top))

    # axis labels and colorbar are shared, so place one each (bottom / left edge / right edge)
    shared_axis_labels(fig, r"system noise $\sigma_{\rm sys}$",
                       r"obs noise $\sigma_{\rm obs}$",
                       x_y=0.125, bottom=bot, top=top)
    shared_cbar(fig, pcm, "grid logZ (scaled per panel)", bottom=bot, top=top)

    # shared legend: grid-best, the proposed incumbent, the gamma colors and the psi markers
    h_ref = [
        Line2D([0], [0], marker="P", color="w", markerfacecolor="cyan",
               markeredgecolor="k", markersize=14, linestyle="none",
               label=f"grid-best ({grid_label})"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="red",
               markeredgecolor="k", markersize=18, linestyle="none",
               label="PRS selection (main)"),
    ]
    h_g = [Line2D([0], [0], marker="o", color="w", markerfacecolor=GCOL[g],
                  markeredgecolor="k", markersize=11, linestyle="none",
                  label=fr"$\gamma={g}$") for g in sorted(GCOL)]
    h_p = [Line2D([0], [0], marker=PMRK[p], color="w", markerfacecolor="gray",
                  markeredgecolor="k", markersize=11, linestyle="none",
                  label=fr"$\psi={p}$") for p in sorted(PMRK)]
    handles = h_ref + h_g + h_p
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center",
               bbox_to_anchor=(0.5, 0.005), ncol=len(handles), fontsize=LEG_FS,
               framealpha=0.9, handletextpad=0.4, columnspacing=1.2)

    out = PLOTS / "fig_sens_landscape.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


if __name__ == "__main__":
    make_fig_sens_landscape()
