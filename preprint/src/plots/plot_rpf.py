# -*- coding: utf-8 -*-
"""Plots for the RPF bandwidth experiment (1D): the convergence of c under the
zoom search and the grid landscape logZ(c).
"""
import numpy as np

from system_models import ROOT


def plot_rpf(model, key, res, ref_row, h_opt, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = res["history"]
    R = len(hist)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # (A) per-round candidate points logZ_sh(c) and the winner
    ax = axes[0]
    cmap = plt.get_cmap("plasma")
    for h in hist:
        r = h["round"]
        col = cmap(r / max(1, R - 1))
        c = np.array(h["c_configs"])
        ax.scatter(c, h["logZ_all"], s=26, color=col, alpha=0.55, edgecolor="none",
                   label=f"round {r+1}", zorder=2)
        ax.scatter([h["winner"]], [h["winner_logZ"]], marker="o", s=110, facecolors="none",
                   edgecolors=col, linewidth=2.0, zorder=4)
    ax.axvline(res["inc_c"], color="red", linestyle="--", linewidth=1.5, label="incumbent c")
    ax.set_xlabel("bandwidth multiplier c  (h = c·h_opt)")
    ax.set_ylabel("logZ (SH-path)")
    ax.set_title(f"RPF bandwidth search (○=round winner, --=incumbent c={res['inc_c']:.3g})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (B) convergence of the incumbent
    ax = axes[1]
    rr = [h["round"] + 1 for h in hist]
    wl = [h["winner_logZ"] for h in hist]
    ax.plot(rr, wl, "o-", color="C0", label="round winner logZ")
    ax.step(rr, np.maximum.accumulate(wl), where="mid", color="red", linewidth=2,
            label="incumbent logZ (running max)")
    ax.set_xlabel("round r")
    ax.set_ylabel("logZ (SH-path, fidelity N)")
    ax.set_title("Incumbent convergence")
    ax.set_xticks(rr)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    suptitle = (f"RPF bandwidth estimation — {model.name} "
                f"(M={res['M']}, N={res['N']:,}, R={R}, γ={res['gamma']}, expand={res['expand']})")
    if ref_row is not None and ref_row.get("rmse") == ref_row.get("rmse"):
        suptitle += (f"\nincumbent c={res['inc_c']:.3g} (h={res['inc_c']*h_opt:.3g}) "
                     f"@N: logZ={ref_row['logZ']:.1f}, RMSE={ref_row['rmse']:.3f}")
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = ROOT / "Results" / f"rpf_{key}{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")


def plot_rpf_grid(model, key, ref, h_opt, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = ref.sort_values("c")
    cb = df.loc[df["logZ"].idxmax()]
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.plot(df["c"], df["logZ"], "o-", color="C0")
    ax.scatter([cb["c"]], [cb["logZ"]], marker="*", s=320, c="red", edgecolor="k", zorder=5,
               label=f"grid-best c={cb['c']:.3g} (h={cb['c']*h_opt:.3g})")
    ax.set_xlabel("bandwidth multiplier c  (h = c·h_opt)")
    ax.set_ylabel("logZ (fidelity N)")
    ax.set_title(f"RPF bandwidth grid ground truth — {model.name}")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = ROOT / "Results" / f"rpf_grid_{key}{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")
