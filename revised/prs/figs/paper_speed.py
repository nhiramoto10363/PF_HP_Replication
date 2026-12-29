# -*- coding: utf-8 -*-
"""収束の速さ（8 問題）: コスト k = 1..10 での現在の選択のスコアを PRS と各手法で比べる。
SHA は予算ごとの別ラン（k = 1, 2, 5, 10）だけ。GP+EI・BOHB・random は途中の選択（trace）。
実行: python -m prs.figs.paper_speed"""
import collections

import numpy as np
from scipy.stats import wilcoxon

from .. import settings as S
from .paper_tables import at, load
from .paper_tex import PROBS

F = S.FIN
CONT = ["bohb", "random", "bo_ei", "bo_ei4"]
SHA = ["sha_restart", "sha_wide"]


def main():
    D = collections.defaultdict(dict)
    for g, r in load("u_main", "u_main_highd", "u_sha_k", "u_sha_k_highd", "w_ablation", "w_ablation_swm", "x_main", "w_bo", "w_bo_highd", "x_sha", "x_sha_swm"):
        c = r["cfg"]; m = c["method"]
        for k in ([c.get("budget_rounds", 10)] if m in SHA else range(1, 11)):
            D[c["problem"], m, k][c["seed"]] = r
    for p in PROBS:
        D[p, "sha_wide", 1] = D[p, "sha_restart", 1]

    def v(p, m, k):
        a = np.array([at(D[p, m, k][s], k) for s in range(10)])
        return np.where(np.isnan(a), -np.inf, a)          # まだ選択がない = −inf
    cnt = collections.Counter()
    for p in PROBS:
        print(f"### {p}")
        for k in range(1, 11):
            a = v(p, F, k); row = []
            for m in CONT + (SHA if k in (1, 2, 5, 10) else []):
                b = v(p, m, k); d = a - b; ok = np.isfinite(d)
                q = wilcoxon(d[ok]).pvalue if ok.sum() >= 3 and np.any(d[ok] != 0) else 1.0
                up = np.median(a) > np.median(b)
                sig = ("*" if np.median(d[ok]) > 0 else "!") if q < 0.05 else ""
                row.append(f"{m}:{'+' if up else 'LOSE'}{sig}")
                cnt[k, m, "n"] += 1; cnt[k, m, "up"] += up; cnt[k, m, "sig"] += sig == "*"; cnt[k, m, "neg"] += sig == "!"
            print(f"  k={k:2d} PRS {np.median(a):.1f} | " + " ".join(row))
    print("### PRS median higher out of 8, significant wins (+) and losses (-)")
    for m in CONT + SHA:
        print(f"{m:12s} " + " ".join(f"k{k}:{cnt[k, m, 'up']}/8(+{cnt[k, m, 'sig']},-{cnt[k, m, 'neg']})" for k in range(1, 11) if cnt[k, m, "n"]))
    print("### Paired mean score differences at costs 2 to 9 and sustained thresholds")
    for p in PROBS:
        A = np.mean([v(p, F, k) for k in range(2, 10)], 0); o = []
        for m in CONT:
            B = np.mean([v(p, m, k) for k in range(2, 10)], 0); d = A - B; ok = np.isfinite(d)
            o.append(f"{m} {np.mean(d[ok]):+.4g} win {(A > B).sum()}/10 p={wilcoxon(d[ok]).pvalue:.3f}")
        print(f"{p:12s} " + " | ".join(o))
        o = []
        for m in CONT + SHA:
            t = np.median(v(p, m, 10)); k = next((k for k in range(1, 11) if all(np.median(v(p, F, j)) >= t for j in range(k, 11))), None)
            o.append(f"{m}:{k}")
        print("             Cost to reach and maintain the threshold " + " ".join(o))


if __name__ == "__main__":
    main()
