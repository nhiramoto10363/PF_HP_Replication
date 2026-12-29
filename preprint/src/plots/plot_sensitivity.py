# -*- coding: utf-8 -*-
"""Plots of the gamma/psi sensitivity analysis: the ref_logZ landscape as a
gamma x psi heatmap, with the incumbents scattered alongside.

Called by run_sensitivity and run_rpf_sensitivity with the result DataFrame.

How to read it:
  - Left: heatmap of the seed-averaged ref_logZ over the (gamma,psi) grid.
    Cells of nearly the same color mean the result is insensitive to gamma and
    psi, that is, stable.
  - Right: the incumbent of each run, on the sys-obs plane for zoom and on the
    c axis for the RPF. A tight cluster means the estimate is stable across
    gamma, psi and the seeds.
"""
import numpy as np

from system_models import ROOT


def plot_sensitivity(model, df, kind, est_cols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = model.key
    gammas = sorted(df["gamma"].unique())
    expands = sorted(df["expand"].unique())

    # (A) heatmap of the seed-averaged ref_logZ over gamma x psi
    grid = np.full((len(expands), len(gammas)), np.nan)
    for i, ex in enumerate(expands):
        for j, ga in enumerate(gammas):
            sub = df[(df["expand"] == ex) & (df["gamma"] == ga)]["ref_logZ"]
            if len(sub):
                grid[i, j] = float(np.mean(sub))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    ax = axes[0]
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(gammas)))
    ax.set_xticklabels([f"{g:g}" for g in gammas])
    ax.set_yticks(range(len(expands)))
    ax.set_yticklabels([f"{e:g}" for e in expands])
    ax.set_xlabel("shrink γ")
    ax.set_ylabel("expand ψ")
    ax.set_title("mean ref logZ over (γ, ψ)\n(uniform color ⇒ insensitive to γ/ψ)")
    for i in range(len(expands)):
        for j in range(len(gammas)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center",
                        color="w", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="ref logZ")

    # (B) scatter of the incumbents, colored by gamma and marked by psi; a tight cluster means stability
    ax = axes[1]
    cmap = plt.get_cmap("plasma")
    markers = ["o", "s", "^", "D", "v", "P", "*"]
    gmap = {g: cmap(i / max(1, len(gammas) - 1)) for i, g in enumerate(gammas)}
    xmap = {e: markers[i % len(markers)] for i, e in enumerate(expands)}
    if kind == "rpf":
        rng = np.random.default_rng(0)
        for _, row in df.iterrows():
            jitter = (rng.random() - 0.5) * 0.04
            ax.scatter(row["inc_c"], jitter, s=70, color=gmap[row["gamma"]],
                       marker=xmap[row["expand"]], alpha=0.8, edgecolor="k", linewidth=0.4)
        ax.set_xlabel("incumbent bandwidth multiplier c")
        ax.set_yticks([])
        ax.set_ylim(-0.2, 0.2)
        ax.set_title("incumbent c per (γ, ψ, seed)\n(tight cluster ⇒ stable estimate)")
    else:
        for _, row in df.iterrows():
            ax.scatter(row["inc_sys"], row["inc_obs"], s=70, color=gmap[row["gamma"]],
                       marker=xmap[row["expand"]], alpha=0.8, edgecolor="k", linewidth=0.4)
        ax.set_xlabel("incumbent system noise (sys)")
        ax.set_ylabel("incumbent obs noise")
        ax.set_title("incumbent (sys, obs) per (γ, ψ, seed)\n(tight cluster ⇒ stable estimate)")
    ax.grid(alpha=0.3)

    # legend: gamma is the color, psi the marker
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=gmap[g],
                      markeredgecolor="k", markersize=9, label=f"γ={g:g}") for g in gammas]
    handles += [Line2D([0], [0], marker=xmap[e], color="k", markerfacecolor="none",
                       markersize=9, label=f"ψ={e:g}", linestyle="none") for e in expands]
    ax.legend(handles=handles, fontsize=8, loc="best", ncol=2)

    n_seed = df["seed"].nunique()
    fig.suptitle(f"Shrink γ / expand ψ sensitivity — {model.name} ({kind}, "
                 f"{len(gammas)}×{len(expands)} grid × {n_seed} seeds)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ROOT / "Results" / "sensitivity" / f"sens_{kind}_{key}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")
