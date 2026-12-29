"""Plot the eight panels in Figure 1."""
import collections
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import u_cost as U
from .pff_time import COL, LAB, INK, MUTED
from .. import settings as S

COL.update({"prs_main_noInc": "#2a78d6", "sha_wide": "#8a4a2a", "bo_ei": "#c2378f", "bo_ei4": "#7a7a75"})
LAB.update({"prs_main_noInc": "PRS", "bo_ei": "GP+EI (N particles)", "bo_ei4": "GP+EI (N/4 particles)"})
METHODS = ["prs_main_noInc", "sha_restart", "sha_wide", "bohb", "random", "bo_ei", "bo_ei4"]


def curve(runs, x, unit):
    V = np.full((len(runs), len(x)), np.nan)
    for i, r in enumerate(runs):
        t = np.array([tr["cost"] for tr in r["trace"]]) / unit(r)
        s = np.array([np.mean(np.asarray(tr["eval_score"], dtype=float)) for tr in r["trace"]])
        s[~np.isfinite(s)] = -np.inf
        j = np.searchsorted(t, x, side="right") - 1
        V[i, j >= 0] = s[j[j >= 0]]
    return V


def plot(titles, target):
    D, K, gbest = U.load()
    # 主手法 = prs_main_noInc: w_ablation・w_ablation_swm・x_main に分かれている
    for g in ("w_ablation", "w_ablation_swm", "x_main", "w_bo", "w_bo_highd"):
        for f in glob.glob(str(U.RES / f"{g}_gpu/search_*.json")):
            r = json.load(open(f)); c = r["cfg"]
            D[c["problem"]][c["method"]][c["seed"]] = r
    KW = collections.defaultdict(lambda: collections.defaultdict(dict))      # sha_wide（候補 32k 点）。k = 1 は sha_restart と同じ
    for g in ("x_sha", "x_sha_swm"):
        for f in glob.glob(str(U.RES / f"{g}_gpu/search_*.json")):
            r = json.load(open(f)); c = r["cfg"]
            KW[c["problem"]][c["budget_rounds"]][c["seed"]] = r
    probs = list(titles)
    nc = 3
    nr = (len(probs) + nc - 1) // nc
    fig, axs = plt.subplots(nr, nc, figsize=(15, 3.9 * nr))
    axs = axs.ravel()
    x = np.linspace(0, 10.0, 501)
    for ax, p in zip(axs, probs):
        lows, highs = [], []
        for m in METHODS:
            if m in ("sha_restart", "sha_wide"):
                KK = K[p] if m == "sha_restart" else KW[p]
                xs, med, lo, hi = [], [], [], []
                for k in sorted(KK):
                    v = np.array([np.mean(np.asarray(r["eval_score"], dtype=float)) for r in KK[k].values()])
                    v[~np.isfinite(v)] = -np.inf
                    q = np.percentile(v, [25, 50, 75], method="nearest")
                    if not np.isfinite(q).all():
                        continue
                    xs.append(np.mean([r["cost"] / U._unit(r) for r in KK[k].values()]))
                    lo.append(q[0]); med.append(q[1]); hi.append(q[2])
                med, lo, hi = map(np.array, (med, lo, hi))
                ax.errorbar(xs, med, yerr=[med - lo, hi - med], color=COL[m], marker="s" if m == "sha_restart" else "D",
                            ms=6, mec="white", mew=1, capsize=3, lw=1.2, ls=":", zorder=4,
                            label="SHA, 32 candidates (more particles with budget)" if m == "sha_restart"
                            else "SHA, 32k candidates at budget k")
                lows.append(lo.min()); highs.append(hi.max())
                continue
            R = list(D[p][m].values())
            V = curve(R, x, U._unit)
            ok = ~np.isnan(V).any(0)
            q = np.percentile(V[:, ok], [25, 50, 75], axis=0, method="nearest")
            q[~np.isfinite(q)] = np.nan
            main_m = m == "prs_main_noInc"
            ax.fill_between(x[ok], q[0], q[2], color=COL[m], alpha=0.18 if main_m else 0.08, lw=0)
            ax.plot(x[ok], q[1], color=COL[m], lw=2.4 if main_m else 1.4, label=LAB[m], zorder=6 if main_m else 3)
            w = x[ok] >= 2.0
            if np.isfinite(q[1][w]).any():
                lows.append(np.nanmin(q[1][w]))
            if main_m:
                highs.append(np.nanmax(q[2]))
        if p in gbest:
            ax.axhline(gbest[p], color=INK, lw=1, ls="--", label="grid best (10×10, N particles)")
            highs.append(gbest[p])
        lo_, hi_ = min(lows), max(highs)
        pad = 0.08 * (hi_ - lo_)
        ax.set_ylim(lo_ - pad, hi_ + pad)
        ax.set_xlim(0, 10.3)
        ax.set_title(titles[p] + f"  (N={S.PROBLEMS[p]['N']}, M={S.PROBLEMS[p]['M']})", color=INK, loc="left", fontsize=10)
        U.style(ax)
    for ax in axs[len(probs):]:
        ax.axis("off")
    for i in range(len(probs)):
        if i % nc == 0:
            axs[i].set_ylabel("score of current choice\n(median over 10 seeds)", color=INK)
        if i >= len(probs) - nc:
            axs[i].set_xlabel("cost used (units of N·T)", color=INK)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.022))
    fig.text(0.5, 0.008, "band: interquartile range over seeds; y-axis starts near the worst median at 2 N·T",
             ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(target, dpi=150)
    plt.close(fig)
