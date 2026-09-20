# -*- coding: utf-8 -*-
"""
Individual figures for the paper (Figures 1 to 3)
=================================================
Reads the Results/*.csv files written by run_*.py and writes individual PNGs
to Results/plots/. Performs no computation.

  - Figure 1: heatmap of the grid reference logZ, overlaid with the search
              trajectory of the proposed method (region rectangles, candidate
              points, grid-best, incumbent)
  - Figure 2: convergence of the logZ / RMSE obtained by evaluating the
              per-round incumbent at the reference fidelity n=N
  - Figure 3: grid reference curve logZ(c) for the RPF bandwidth, with a
              vertical line at the incumbent c of the proposed method

Required CSV files:
  Fig1: grid_reference_{key}.csv, mf_search_{key}_summary.csv, mf_search_{key}_rounds.csv
  Fig2: mf_search_{key}_rounds.csv
  Fig3: rpf_grid_{key}.csv, rpf_{key}_rounds.csv
"""
import numpy as np
import pandas as pd

from system_models import ROOT, MODELS

RESULTS = ROOT / "Results"
PLOTS = RESULTS / "plots"
GRID_DIR = RESULTS / "grid_search"

# --- Shared font sizes for the paper figures (larger on combined figures) ---
TITLE_FS = 20    # figure title (suptitle)
PANEL_FS = 16    # panel title (model name and so on)
LABEL_FS = 15    # axis labels
TICK_FS = 12     # tick labels
CBAR_FS = 13     # colorbar label
LEG_FS = 14      # legend


def _ax_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)
    return plt


def _shared_legend(fig, handles, labels, ncol, y=0.01, fs=LEG_FS):
    """Place a single shared legend at the bottom center, instead of repeating one in every panel."""
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=ncol, fontsize=fs, framealpha=0.9, handletextpad=0.5,
               columnspacing=1.6)


# ---------------------------------------------------------------------
# Shared decoration for the three side-by-side model panels.
#   logZ differs by orders of magnitude between models (RW: 1e2, L63: 1e4,
#   L96: 1e5), so collapsing to a single colorbar requires normalizing each
#   panel to 0-1. The absolute values lost that way are written as a range in
#   each panel subtitle.
# ---------------------------------------------------------------------
def _fmt_logz(v):
    """Format logZ for a panel subtitle (exponential notation when |v| >= 1e5)."""
    a = abs(v)
    if a >= 1e5:
        e = int(np.floor(np.log10(a)))
        return rf"{v / 10 ** e:.2f}\times 10^{{{e}}}"
    return f"{v:.0f}"


def draw_scaled_landscape(ax, sv, ov, Z, vmin_pct=35):
    """Draw the logZ landscape, normalized to 0-1 within the panel.

    Everything below the vmin_pct percentile saturates to 0, which looks the
    same as the earlier clipping. Returns (pcm, vmin, vmax), where vmin is the
    saturation floor and vmax is the grid maximum (that is, grid-best).
    """
    zf = Z[np.isfinite(Z)]
    vmax, vmin = float(zf.max()), float(np.percentile(zf, vmin_pct))
    Zn = (np.clip(Z, vmin, vmax) - vmin) / max(vmax - vmin, 1e-12)
    pcm = ax.pcolormesh(sv, ov, Zn, shading="gouraud", cmap="viridis",
                        vmin=0.0, vmax=1.0)
    return pcm, vmin, vmax


def scaled_panel_title(name, vmin, vmax):
    """Model name plus the two ends of the panel color scale.

    The lower end is the saturation floor, so this is the color range rather
    than the data range.
    """
    return f"{name}\n" + rf"color range $[{_fmt_logz(vmin)},\,{_fmt_logz(vmax)}]$"


def shared_cbar(fig, pcm, label, bottom, top, x=0.905, width=0.012):
    """Place a single normalized colorbar at the right edge, instead of one per panel."""
    h = top - bottom
    cax = fig.add_axes([x, bottom + 0.12 * h, width, 0.76 * h])
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.set_label(label, fontsize=CBAR_FS)
    cb.ax.tick_params(labelsize=TICK_FS)
    return cb


def shared_axis_labels(fig, xlabel, ylabel, x_y, bottom, top, x_center=0.47):
    """Place one axis label at the bottom center and one at the left edge, instead of repeating them in every panel."""
    fig.text(x_center, x_y, xlabel, ha="center", va="bottom", fontsize=LABEL_FS)
    fig.text(0.008, 0.5 * (bottom + top), ylabel, ha="left", va="center",
             rotation="vertical", fontsize=LABEL_FS)


def load_grid(key):
    """Return the grid-search result under a common schema.

    Columns: sys, obs, logZ, rmse, is_best. The seed-averaged file
    (grid_search/grid_sweep_{key}_mean.csv) takes **precedence** when present,
    and grid-best is then taken from the averaged landscape
    (is_mean_grid_best); otherwise the single-seed
    grid_reference_{key}.csv is used. Returns (df, label), where label is the
    text shown in the figure, such as "seed-mean (k seeds)".
    """
    mean_csv = GRID_DIR / f"grid_sweep_{key}_mean.csv"
    if mean_csv.exists():
        m = pd.read_csv(mean_csv)
        n = int(m["n_seed"].max()) if "n_seed" in m else 0
        df = pd.DataFrame({"sys": m["sys"], "obs": m["obs"], "logZ": m["logZ_mean"],
                           "rmse": m["rmse_mean"], "is_best": m["is_mean_grid_best"]})
        return df, f"seed-mean ({n} seeds)"
    g = pd.read_csv(RESULTS / f"grid_reference_{key}.csv")
    df = pd.DataFrame({"sys": g["sys"], "obs": g["obs"], "logZ": g["logZ"],
                       "rmse": g["rmse"], "is_best": g["is_grid_best"]})
    return df, "single seed"


def load_rpf_grid(key):
    """Return the RPF bandwidth grid result under a common schema.

    Columns: c, logZ, logZ_std, rmse, is_best. The seed-averaged file
    (grid_search/rpf_grid_sweep_{key}_mean.csv) takes precedence when present,
    and grid-best is then taken from the averaged curve (is_mean_grid_best);
    otherwise the single-seed rpf_grid_{key}.csv is used. Returns (df, label);
    df is sorted by increasing c.
    """
    mean_csv = GRID_DIR / f"rpf_grid_sweep_{key}_mean.csv"
    if mean_csv.exists():
        m = pd.read_csv(mean_csv).sort_values("c")
        n = int(m["n_seed"].max()) if "n_seed" in m else 0
        df = pd.DataFrame({"c": m["c"], "logZ": m["logZ_mean"], "logZ_std": m["logZ_std"],
                           "rmse": m["rmse_mean"], "is_best": m["is_mean_grid_best"]})
        return df, f"seed-mean ({n} seeds)"
    g = pd.read_csv(RESULTS / f"rpf_grid_{key}.csv").sort_values("c")
    df = pd.DataFrame({"c": g["c"], "logZ": g["logZ"], "logZ_std": np.nan,
                       "rmse": g["rmse"], "is_best": g["is_grid_best"]})
    return df, "single seed"


# =====================================================================
# Figure 1: grid landscape + proposed search trajectory
# =====================================================================
def make_fig1(key, vmin_pct=35):
    plt = _ax_setup()
    from matplotlib.patches import Rectangle
    model = MODELS[key]()
    grid, grid_label = load_grid(key)            # prefer the seed-averaged logZ landscape and grid-best
    summ = pd.read_csv(RESULTS / f"mf_search_{key}_summary.csv")
    rnds = pd.read_csv(RESULTS / f"mf_search_{key}_rounds.csv")

    sv = np.sort(grid["sys"].unique())
    ov = np.sort(grid["obs"].unique())
    Z = (grid.pivot(index="obs", columns="sys", values="logZ")
         .reindex(index=ov, columns=sv).to_numpy())
    zf = Z[np.isfinite(Z)]
    vmax = float(zf.max())
    vmin = float(np.percentile(zf, vmin_pct))

    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    pcm = ax.pcolormesh(sv, ov, np.clip(Z, vmin, vmax), shading="gouraud",
                        cmap="viridis", vmin=vmin, vmax=vmax)
    cb = fig.colorbar(pcm, ax=ax)
    cb.set_label(f"grid reference logZ [{grid_label}] (clipped at {vmin_pct}th pct)")

    R = int(rnds["round"].max()) + 1
    cmap = plt.get_cmap("autumn")
    for _, h in rnds.iterrows():
        r = int(h["round"])
        col = cmap(r / max(1, R - 1))
        cand = summ[summ["round"] == r]
        ax.scatter(cand["sys"], cand["obs"], s=22, color=col, alpha=0.8,
                   edgecolor="k", linewidth=0.3, zorder=3, label=f"round {r+1}")
        ax.add_patch(Rectangle((h["box_sys_lo"], h["box_obs_lo"]),
                               h["box_sys_hi"] - h["box_sys_lo"], h["box_obs_hi"] - h["box_obs_lo"],
                               fill=False, edgecolor=col, linewidth=1.4, linestyle="--", zorder=4))
        ax.scatter([h["winner_sys"]], [h["winner_obs"]], marker="o", s=90, facecolors="none",
                   edgecolors=col, linewidth=1.8, zorder=5)
    gb = grid[grid["is_best"]].iloc[0]
    ax.scatter([gb["sys"]], [gb["obs"]], marker="P", s=240, c="cyan", edgecolor="k",
               zorder=6, label="grid-best")
    inc = rnds.iloc[-1]
    ax.scatter([inc["inc_sys"]], [inc["inc_obs"]], marker="*", s=420, c="red", edgecolor="k",
               zorder=7, label="proposed selection")

    ax.set_xlabel(r"system noise $\sigma_{\rm sys}$")
    ax.set_ylabel(r"obs noise $\sigma_{\rm obs}$")
    ax.set_title(f"Grid likelihood landscape + proposed search — {model.name}")
    ax.legend(fontsize=7, loc="best", framealpha=0.85)
    fig.tight_layout()
    out = PLOTS / f"fig1_landscape_{key}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


# =====================================================================
# Figure 1 (simple): grid landscape plus grid-best/incumbent only (3 models, one figure)
# =====================================================================
def make_fig1_simple(keys=("rw", "l63", "l96"), vmin_pct=35, show_rounds=False):
    """Simplified version of fig1.

    Overlays **only** grid-best and the final incumbent of the proposed method
    on a logZ heatmap restricted to the grid search range; the search
    trajectory and the region rectangles are not drawn. The three models are
    laid out as three panels in one row and written as a single figure. With
    show_rounds=True the candidate points of each round are scattered in a
    per-round color (early to late) and the figure is saved under a different
    name.
    """
    plt = _ax_setup()
    import matplotlib as mpl
    keys = [k for k in keys
            if (GRID_DIR / f"grid_sweep_{k}_mean.csv").exists()
            or (RESULTS / f"grid_reference_{k}.csv").exists()]
    if not keys:
        print("  skip fig1_simple: no grid result (sweep mean / single seed)")
        return
    rcmap = plt.get_cmap("autumn")               # round color (early = yellow, late = red)
    fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 4.9))
    if len(keys) == 1:
        axes = [axes]

    grid_label = "single seed"
    pcm = None
    for ax, key in zip(axes, keys):
        model = MODELS[key]()
        grid, grid_label = load_grid(key)        # prefer the seed average
        sv = np.sort(grid["sys"].unique())
        ov = np.sort(grid["obs"].unique())
        Z = (grid.pivot(index="obs", columns="sys", values="logZ")
             .reindex(index=ov, columns=sv).to_numpy())
        # normalize to 0-1 within the panel, so that one colorbar at the right edge suffices
        pcm, vmin, vmax = draw_scaled_landscape(ax, sv, ov, Z, vmin_pct)

        if show_rounds:                          # candidate points of each round, in the round color
            summ = pd.read_csv(RESULTS / f"mf_search_{key}_summary.csv")
            R = int(summ["round"].max()) + 1
            for r in range(R):
                cand = summ[summ["round"] == r]
                ax.scatter(cand["sys"], cand["obs"], s=16, color=rcmap(r / max(1, R - 1)),
                           alpha=0.8, edgecolor="k", linewidth=0.25, zorder=3)

        gb = grid[grid["is_best"]].iloc[0]
        ax.scatter([gb["sys"]], [gb["obs"]], marker="P", s=240, c="cyan", edgecolor="k",
                   zorder=6)
        rnds = pd.read_csv(RESULTS / f"mf_search_{key}_rounds.csv")
        inc = rnds.iloc[-1]
        ax.scatter([inc["inc_sys"]], [inc["inc_obs"]], marker="*", s=420, c="red", edgecolor="k",
                   zorder=7)

        ax.set_xlim(sv.min(), sv.max())          # restrict to the area covered by the grid
        ax.set_ylim(ov.min(), ov.max())
        # axis labels are placed once at the bottom and once at the left edge, not per panel
        ax.set_title(scaled_panel_title(model.name, vmin, vmax), fontsize=PANEL_FS)
        ax.tick_params(labelsize=TICK_FS)

    title = "Grid likelihood landscape: grid-best vs PRS" + (
        " (+ per-round candidates)" if show_rounds else " selection")
    fig.suptitle(title, y=1.00, fontsize=TITLE_FS)
    bot, top = (0.34, 0.92) if show_rounds else (0.17, 0.92)
    fig.tight_layout(rect=(0.035, bot, 0.89, top))

    # axis labels and colorbar are shared, so place one each (bottom / left edge / right edge)
    shared_axis_labels(fig, r"system noise $\sigma_{\rm sys}$",
                       r"obs noise $\sigma_{\rm obs}$",
                       x_y=(0.275 if show_rounds else 0.095), bottom=bot, top=top)
    shared_cbar(fig, pcm, "grid logZ (scaled per panel)", bottom=bot, top=top)

    # one shared legend at the bottom: grid-best and incumbent are identical in every panel
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="P", color="w", markerfacecolor="cyan", markeredgecolor="k",
               markersize=15, linestyle="none", label=f"grid-best ({grid_label})"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="red", markeredgecolor="k",
               markersize=20, linestyle="none", label="PRS selection"),
    ]
    _shared_legend(fig, handles, [h.get_label() for h in handles], ncol=2,
                   y=(0.155 if show_rounds else 0.005))

    if show_rounds:                              # shared horizontal colorbar for the round index, at the bottom
        # added after tight_layout, so that manually placed axes do not disturb the layout computation
        sm = mpl.cm.ScalarMappable(cmap=rcmap, norm=mpl.colors.Normalize(0, 1))
        cax = fig.add_axes([0.30, 0.100, 0.40, 0.020])
        rcb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        rcb.set_label("search round (early → late)", fontsize=CBAR_FS)
        rcb.set_ticks([0, 1]); rcb.set_ticklabels(["first", "last"])
        rcb.ax.tick_params(labelsize=TICK_FS)
    out = PLOTS / ("fig1_landscape_rounds.png" if show_rounds else "fig1_landscape_simple.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


# =====================================================================
# Figure 1b: per-round search-bound convergence (two panels, sys / obs)
# =====================================================================
_FIG1B_PARAMS = {
    "sys": ("box_sys_lo", "box_sys_hi", "inc_sys", "sys", r"system noise $\sigma_{\rm sys}$"),
    "obs": ("box_obs_lo", "box_obs_hi", "inc_obs", "obs", r"obs noise $\sigma_{\rm obs}$"),
}


def _fig1b_panel(ax, key, param, xlabel=True, ylabel=True, title=None, legend=True):
    """Draw one (model, param) panel of the search-bound convergence on ax.

    Shared by the standalone make_fig1b and the combined version; param is
    "sys" or "obs". Round 0 is the starting point: the initial value (the
    initial center of ZOOM_SETTINGS) together with the initial search box.
    With legend=False no per-panel legend is drawn, since the combined version
    places a single shared legend at the bottom.
    """
    from search.settings import ZOOM_SETTINGS
    klo, khi, kinc, gcol, ylab = _FIG1B_PARAMS[param]
    rnds = pd.read_csv(RESULTS / f"mf_search_{key}_rounds.csv").sort_values("round")
    grid, grid_label = load_grid(key)            # prefer the seed-averaged grid-best
    gbest = float(grid[grid["is_best"]].iloc[0][gcol])
    rr = rnds["round"].to_numpy() + 1            # search rounds are 1..R (round 0 is reserved for the initial value)
    lo, hi = rnds[klo].to_numpy(), rnds[khi].to_numpy()
    inc = rnds[kinc].to_numpy()

    # --- prepend round 0 (initial value): incumbent = initial center, search box = initial region (= the box of round 1) ---
    c0 = float(ZOOM_SETTINGS[key]["center"][0 if param == "sys" else 1])
    rr = np.concatenate([[0], rr])
    lo = np.concatenate([[lo[0]], lo])           # box of the initial region (same as the inner round-0 box)
    hi = np.concatenate([[hi[0]], hi])
    inc = np.concatenate([[c0], inc])

    ax.fill_between(rr, lo, hi, color="C0", alpha=0.15, zorder=1, label="search range")
    ax.plot(rr, lo, "-", color="C0", lw=1.2, alpha=0.7, zorder=2)
    ax.plot(rr, hi, "-", color="C0", lw=1.2, alpha=0.7, zorder=2)
    ax.plot(rr, inc, "o-", color="C3", lw=1.8, ms=5, zorder=4, label="current best")
    ax.scatter([0], [c0], marker="D", s=40, c="C3", edgecolor="k", lw=0.6, zorder=5,
               label="initial value (round 0)")
    ax.axhline(gbest, color="k", ls="--", lw=1.5, zorder=3,
               label=f"grid-best ({grid_label})")
    if xlabel:
        ax.set_xlabel("round $k$", fontsize=LABEL_FS)
    if ylabel:
        ax.set_ylabel(ylab, fontsize=LABEL_FS)
    if title:
        ax.set_title(title, fontsize=PANEL_FS)
    ax.set_xticks(rr)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=LEG_FS - 3, loc="best", framealpha=0.85)


def make_fig1b(key):
    """Draw the per-round search bounds and the incumbent in two panels, sys and obs.

    grid-best is shown as a horizontal line, so that the convergence of the
    search region towards it is easy to read. This is a lightweight companion
    to fig1, whose heatmap and trajectory carry too much detail to read the
    convergence off.
    """
    plt = _ax_setup()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for ax, param in zip(axes, ("sys", "obs")):
        _fig1b_panel(ax, key, param)
    fig.suptitle(f"Search-bound convergence — {MODELS[key]().name}", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = PLOTS / f"fig1b_bounds_{key}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


def make_fig1b_combined(keys=("rw", "l63", "l96")):
    """Combine fig1b (search-bound convergence) into one 6-panel figure.

    Columns are the three models and rows the two parameters (system noise on
    top, observation noise below). Each panel has its own y axis.
    """
    plt = _ax_setup()
    keys = [k for k in keys if (RESULTS / f"mf_search_{k}_rounds.csv").exists()]
    if not keys:
        print("  skip fig1b_combined: no mf_search_*_rounds.csv")
        return
    params = ["sys", "obs"]                       # rows: system on top, obs below
    fig, axes = plt.subplots(2, len(keys), figsize=(5.2 * len(keys), 8.4), squeeze=False)
    for ri, param in enumerate(params):
        for ci, key in enumerate(keys):
            _fig1b_panel(axes[ri][ci], key, param,
                         xlabel=(ri == len(params) - 1),   # x label on the bottom row only
                         ylabel=(ci == 0),                  # y label on the leftmost column only
                         title=(MODELS[key]().name if ri == 0 else None),  # model name on the top row
                         legend=False)                      # one shared legend at the bottom
    fig.suptitle("Search-bound convergence: search range vs grid-best / current best",
                 y=1.00, fontsize=TITLE_FS)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))

    # one shared legend at the bottom: the four entries are identical in all six panels
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="C0", alpha=0.15, label="search range"),
        Line2D([0], [0], marker="o", color="C3", lw=1.8, ms=6, label="current best"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="C3", markeredgecolor="k",
               markersize=8, linestyle="none", label="initial value (round 0)"),
        Line2D([0], [0], color="k", ls="--", lw=1.5, label="grid-best (seed-mean)"),
    ]
    _shared_legend(fig, handles, [h.get_label() for h in handles], ncol=4, y=0.005)
    out = PLOTS / "fig1b_bounds_combined.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


# =====================================================================
# Figure 2: per-round incumbent reference convergence (logZ + RMSE)
# =====================================================================
def make_fig2(key):
    plt = _ax_setup()
    model = MODELS[key]()
    rnds = pd.read_csv(RESULTS / f"mf_search_{key}_rounds.csv")
    rr = rnds["round"] + 1

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    l1 = ax.plot(rr, rnds["ref_logZ"], "o-", color="C0", label="current best logZ @N")[0]
    ax.set_xlabel("round r")
    ax.set_ylabel("reference logZ (n=N)", color="C0")
    ax.tick_params(axis="y", labelcolor="C0")
    ax.set_xticks(rr)
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    l2 = ax2.plot(rr, rnds["ref_rmse"], "s--", color="C3", label="current best RMSE @N")[0]
    ax2.set_ylabel("reference RMSE (n=N)", color="C3")
    ax2.tick_params(axis="y", labelcolor="C3")

    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=9, loc="best")
    ax.set_title(f"Incumbent convergence (per-round reference) — {model.name}")
    fig.tight_layout()
    out = PLOTS / f"fig2_convergence_{key}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


# =====================================================================
# Figure 3: RPF bandwidth grid curve + proposed incumbent c
# =====================================================================
def _fig3_panel(ax, key, ylabel=True, legend=True):
    """Draw the RPF bandwidth curve of one model on ax.

    Shared by the standalone make_fig3 and the combined version. With
    legend=False no per-panel legend is drawn and only the values of grid-best
    c and incumbent c are annotated inside the panel, since the combined
    version places a single shared legend at the bottom.
    """
    grid, grid_label = load_rpf_grid(key)        # prefer the seed-averaged logZ(c) and grid-best
    rnds = pd.read_csv(RESULTS / f"rpf_{key}_rounds.csv")
    inc = rnds.iloc[-1]

    ax.plot(grid["c"], grid["logZ"], "o-", color="C0", label=f"grid logZ(c) [{grid_label}]")
    if grid["logZ_std"].notna().any():           # for a seed average, show the spread across seeds as a band
        std = grid["logZ_std"].to_numpy()
        ax.fill_between(grid["c"], grid["logZ"] - std, grid["logZ"] + std,
                        color="C0", alpha=0.15, zorder=1, label=r"$\pm$1 std over seeds")
    gb = grid.loc[grid["is_best"]].iloc[0] if grid["is_best"].any() else grid.loc[grid["logZ"].idxmax()]
    ax.scatter([gb["c"]], [gb["logZ"]], marker="P", s=220, c="cyan", edgecolor="k",
               zorder=5, label="grid-best")
    ax.axvline(inc["inc_c"], color="red", linestyle="--", linewidth=2,
               label="proposed selection")
    ax.scatter([inc["inc_c"]], [inc["ref_logZ"]], marker="*", s=320, c="red", edgecolor="k", zorder=6)

    ax.set_xlabel(r"bandwidth multiplier $c$  ($h = c\,h_{\rm opt}$)", fontsize=LABEL_FS)
    if ylabel:
        ax.set_ylabel("reference logZ (n=N)", fontsize=LABEL_FS)
    ax.set_title(MODELS[key]().name, fontsize=PANEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    ax.grid(alpha=0.3)
    if legend:
        ax.legend(fontsize=LEG_FS - 3, loc="best")
    else:                                        # annotate the values only, since they differ between models
        ax.text(0.03, 0.03, f"grid-best $c$={gb['c']:.3g}\nprop. $c$={inc['inc_c']:.3g}",
                transform=ax.transAxes, fontsize=TICK_FS, va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.85))


def make_fig3(key):
    plt = _ax_setup()
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    _fig3_panel(ax, key)
    ax.set_title(f"RPF bandwidth curve — {MODELS[key]().name}")
    fig.tight_layout()
    out = PLOTS / f"fig3_rpf_{key}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


def make_fig3_combined(keys=("rw", "l63", "l96")):
    """Combine the RPF bandwidth curves (fig3) of the three models into one figure."""
    plt = _ax_setup()
    keys = [k for k in keys if (RESULTS / f"rpf_{k}_rounds.csv").exists()]
    if not keys:
        print("  skip fig3_combined: no rpf_*_rounds.csv")
        return
    fig, axes = plt.subplots(1, len(keys), figsize=(6.0 * len(keys), 5.2))
    if len(keys) == 1:
        axes = [axes]
    for i, (ax, key) in enumerate(zip(axes, keys)):
        _fig3_panel(ax, key, ylabel=(i == 0),    # the logZ scale is model specific, so each panel has its own y axis
                    legend=False)                # one shared legend at the bottom
    fig.suptitle("RPF bandwidth curve: grid logZ(c) vs proposed selection",
                 y=1.00, fontsize=TITLE_FS)
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))

    # one shared legend at the bottom: the curves, bands and markers are the same in every panel
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    label0 = "grid logZ(c) (" + load_rpf_grid(keys[0])[1] + ")"
    handles = [
        Line2D([0], [0], marker="o", color="C0", lw=1.8, ms=6, label=label0),
        Patch(facecolor="C0", alpha=0.15, label=r"$\pm$1 std over seeds"),
        Line2D([0], [0], marker="P", color="w", markerfacecolor="cyan", markeredgecolor="k",
               markersize=14, linestyle="none", label="grid-best"),
        Line2D([0], [0], marker="*", color="red", markerfacecolor="red", markeredgecolor="k",
               markersize=16, ls="--", lw=2, label="proposed selection"),
    ]
    _shared_legend(fig, handles, [h.get_label() for h in handles], ncol=4, y=0.005)
    out = PLOTS / "fig3_rpf_combined.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")
