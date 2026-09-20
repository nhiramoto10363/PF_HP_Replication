# -*- coding: utf-8 -*-
"""Plots for the proposed method (Zoom+CRN): the narrowing search region and
the convergence of the incumbent.

Called by `estimate/run_{rw,l63,l96}.py` with the res returned by zoom_search.
"""
import numpy as np

from system_models import ROOT


def plot_zoom(model, res, ref_row, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    hist = res["history"]
    R = len(hist)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # (A) search plane: per-round sample points, zoom rectangles and winners, with the final incumbent as a star
    ax = axes[0]
    cmap = plt.get_cmap("plasma")
    for h in hist:
        r = h["round"]
        col = cmap(r / max(1, R - 1))
        cfg = np.array(h["configs"])
        ax.scatter(cfg[:, 0], cfg[:, 1], s=28, color=col, alpha=0.55,
                   edgecolor="none", zorder=2, label=f"round {r+1}")
        lo, hi = h["box"]
        ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1],
                               fill=False, edgecolor=col, linewidth=1.6,
                               linestyle="--", zorder=3))
        w = h["winner"]
        ax.scatter([w[0]], [w[1]], marker="o", s=120, facecolors="none",
                   edgecolors=col, linewidth=2.0, zorder=4)
    inc = res["inc_phi"]
    ax.scatter([inc[0]], [inc[1]], marker="*", s=420, c="red", edgecolor="k",
               zorder=6, label="incumbent")
    ax.set_xlabel("system noise (sys)")
    ax.set_ylabel("obs noise")
    ax.set_title("Search-region refinement (zoom)\n(dashed box = R_r, ○ = round winner, ★ = incumbent)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    # (B) convergence: the per-round winner logZ and the incumbent logZ (a running max)
    ax = axes[1]
    rr = [h["round"] + 1 for h in hist]
    wl = [h["winner_logZ"] for h in hist]
    ax.plot(rr, wl, "o-", color="C0", label="round winner logZ")
    ax.step(rr, np.maximum.accumulate(wl), where="mid", color="red", linewidth=2,
            label="incumbent logZ (running max)")
    ax.set_xlabel("round r")
    ax.set_ylabel("logZ (full-horizon, fidelity N)")
    ax.set_title("Incumbent convergence")
    ax.set_xticks(rr)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    suptitle = (f"MF-PF Search + Region Refinement — {model.name} "
                f"(M={res['M']}, N={res['N']:,}, R={R}, γ={res['gamma']}, "
                f"expand={res['expand']}, sampling={res['sampling']})")
    if ref_row is not None and ref_row.get("rmse") == ref_row.get("rmse"):  # not NaN
        suptitle += f"\nincumbent @N: logZ={ref_row['logZ']:.1f}, RMSE={ref_row['rmse']:.3f}"
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ROOT / "Results" / f"mf_search_{model.key}{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[+] Saved: {out}")
