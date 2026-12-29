# -*- coding: utf-8 -*-
"""本文・回答書の表の元になる集計（主手法 = settings.FIN の数値の再計算）。
生の結果（prs/results/*_gpu）だけから作る。スコアは選んだ設定の N 粒子・独立乱数 5 回の平均（非有限が 1 回でもあれば −inf）。
対応差は同じ seed どうしの差（主手法 − 相手）の平均 ± SE と Wilcoxon の符号付き順位検定（両側）。
実行: python -m prs.figs.paper_tables→ 標準出力（Markdown）"""
import collections
import glob
import json

import numpy as np
from scipy.stats import wilcoxon

from .. import settings as S

from . import RES
F = S.FIN
GRID = [p for p in S.W_GRID_PROBLEMS if p != "l63"]
PROBS = GRID + S.W_HIGHD_PROBLEMS
KS = (1, 2, 5, 10)


def load(*grids):
    for g in grids:
        for f in sorted(glob.glob(str(RES / f"{g}_gpu/search_*.json"))):
            yield g, json.load(open(f))


def at(r, k, key="eval_score"):
    unit = r["budget"] / float(r["cfg"].get("budget_rounds", S.K_ROUNDS))
    t = np.array([x["cost"] for x in r["trace"]]) / unit
    j = np.searchsorted(t, k + 1e-9, side="right") - 1
    if j < 0:
        return np.nan
    v = np.mean(np.asarray(r["trace"][j][key], float))
    return v if np.isfinite(v) else (-np.inf if key == "eval_score" else np.inf)


def pdiff(a, b):
    d = a - b
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return f"n={len(d)}"
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    n = "" if len(d) == 10 else f", n={len(d)}"
    return f"{d.mean():+.4g}±{d.std(ddof=1) / np.sqrt(len(d)):.2g} (p={p:.3f}{n})"


def main():
    D = collections.defaultdict(dict)                      # D[problem, method, k][seed] = run（SHA は予算ごとの別ラン）
    for g, r in load("u_main", "u_main_highd", "u_sha_k", "u_sha_k_highd", "w_ablation", "w_ablation_swm", "x_main",
                     "x_ablation", "x_ablation_swm", "w_bo", "w_bo_highd", "x_sha", "x_sha_swm"):
        c = r["cfg"]
        m = c["method"]
        for k in ([c.get("budget_rounds", 10)] if m.startswith("sha") else KS):
            D[c["problem"], m, k][c["seed"]] = r
    for p in PROBS:                                        # sha_wide の k = 1 は sha_restart と同じ
        D[p, "sha_wide", 1] = D[p, "sha_restart", 1]

    def vec(p, m, k, key="eval_score"):
        R = D[p, m, k]
        return np.array([at(R[s], k, key) if s in R else np.nan for s in range(10)])

    G = collections.defaultdict(list)
    for f in glob.glob(str(RES / "u_grid_gpu/*.json")):
        r = json.load(open(f))
        if r["cfg"].get("n_div", 1) == 1:
            G[r["cfg"]["problem"]].append(r)

    base = ["sha_restart", "sha_wide", "bohb", "random", "bo_ei", "bo_ei4"]
    print("## Groups with a seed count other than 10")
    miss = [(p, m, k, len(D[p, m, k])) for p in PROBS for m in [F] + base for k in KS if len(D[p, m, k]) != 10]
    print(miss or "None")

    print("\n## Full-size grid, five seeds. Score maximum and RMSE minimum")
    for p in GRID:
        phi = np.array(G[p][0]["phi"])
        s = np.array([r["score"] for r in G[p]], float)
        e = np.array([r["rmse"] for r in G[p]], float)
        i, j = int(np.argmax(s.mean(0))), int(np.nanargmin(e.mean(0)))
        for lab, q in (("score", i), ("rmse", j)):
            print(f"{p:11s} {lab:5s} phi={np.round(phi[q], 3)} score={s[:, q].mean():.1f}±{s[:, q].std(ddof=1):.1f} rmse={e[:, q].mean():.4f} (seeds={len(s)})")

    print("\n## Cost 10. Median score [quartiles], median RMSE and median selected parameters")
    for p in PROBS:
        print(f"### {p} {S.PROBLEMS[p].get('names', ('sys', 'obs'))}")
        for m in [F] + base:
            v = vec(p, m, 10)
            q = np.percentile(v, [25, 50, 75]) if np.isfinite(v).all() else np.percentile(v, [25, 50, 75], method="nearest")
            P = np.array([D[p, m, 10][s]["phi"] for s in sorted(D[p, m, 10])])
            print(f"{m:15s} {q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}] rmse={np.median(vec(p, m, 10, 'eval_rmse')):.4f} "
                  f"nonfinite={int((~np.isfinite(v)).sum())} phi={np.round(np.median(P, 0), 3)}")

    print("\n## Paired RMSE differences at cost 10 (PRS minus baseline)")
    for p in PROBS:
        print(f"{p:12s} " + " | ".join(f"{m} {pdiff(vec(p, F, 10, 'eval_rmse'), vec(p, m, 10, 'eval_rmse'))}" for m in base))

    print("\n## Reduced grid with floor(N/M) particles, five seeds. Cross-evaluation at N")
    for p in GRID:
        L = [r for f in glob.glob(str(RES / "u_grid_gpu/*.json")) for r in [json.load(open(f))] if r["cfg"]["problem"] == p and r["cfg"].get("n_div", 1) != 1]
        s, e = np.array([r["score"] for r in L], float).mean(0), np.array([r["rmse"] for r in L], float).mean(0)
        S_, E_ = np.array([r["score"] for r in G[p]], float).mean(0), np.array([r["rmse"] for r in G[p]], float).mean(0)
        i, j = int(np.nanargmax(np.where(np.isfinite(s), s, -np.inf))), int(np.argmax(S_))
        phi = np.array(G[p][0]["phi"])
        print(f"{p:11s} n={L[0]['n']} best phi={np.round(phi[i], 3)} score={s[i]:.1f} rmse={e[i]:.3f} (at N: {S_[i]:.1f}, {E_[i]:.3f}) | "
              f"N-best phi={np.round(phi[j], 3)} at N: {S_[j]:.1f}, {E_[j]:.3f}; at n: {s[j]:.1f}, {e[j]:.3f}")

    print("\n## Median scores at costs 1, 2, 5 and 10")
    for p in PROBS:
        print(f"{p:12s} " + " | ".join(f"{m}: " + "/".join(f"{np.median(vec(p, m, k)):.1f}" for k in KS) for m in [F] + base))
    print("\n## Paired score differences (PRS minus baseline)")
    for p in PROBS:
        for m in base:
            print(f"{p:12s} {m:12s} " + " | ".join(f"k={k} {pdiff(vec(p, F, k), vec(p, m, k))}" for k in KS))
    print("\n## Counts of higher median scores and significant differences (p < 0.05)")
    for m in base:
        o = []
        for k in KS:
            up = sum(np.median(vec(p, F, k)) > np.median(vec(p, m, k)) for p in PROBS)
            sg = [0, 0]
            for p in PROBS:
                d = vec(p, F, k) - vec(p, m, k)
                d = d[np.isfinite(d)]
                if len(d) >= 3 and np.any(d != 0) and wilcoxon(d).pvalue < 0.05:
                    sg[int(np.median(d) < 0)] += 1
            o.append(f"k={k}: {up}/{len(PROBS)}, +{sg[0]}, -{sg[1]}")
        print(f"{m:12s} " + " | ".join(o))

    print("\n## Ablation (PRS minus variant)")
    for p in S.W_ABL_PROBLEMS + S.W_ABL_SWM_PROBLEMS:
        for m in S.FIN_ABLATIONS:
            if D[p, m, 10]:
                print(f"{p:12s} {m:18s} n={len(D[p, m, 10])} " + " | ".join(f"k={k} {pdiff(vec(p, F, k), vec(p, m, k))}" for k in (2, 5, 10)))

    print("\n## Sensitivity to gamma and psi at cost 10 (variant minus default)")
    Y = collections.defaultdict(dict)
    for _, r in load("y_gp", "y_gp_swm"):
        c = r["cfg"]
        Y[c["problem"], c["gamma"], c["psi"]][c["seed"]] = r
    for (p, g, s_), R in sorted(Y.items()):
        a = np.array([at(R[s], 10) for s in range(10)])
        print(f"{p:12s} ({g}, {s_}) n={len(R)} median={np.median(a):.1f} {pdiff(a, vec(p, F, 10))}")


if __name__ == "__main__":
    main()
