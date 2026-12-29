# -*- coding: utf-8 -*-
"""早期脱落の影響（§4.4）: (1) グリッド最良点の seed によるぶれ (2) 落ちた最良候補の、その後のラウンドでの回復
(3) N 粒子で評価するので小 n の選抜がない手法（random, GP+EI(N)）との比較。
a9_direct_*.json（各ラウンドの候補を N 粒子・3 反復で再評価した q）と history を使う。
実行: python -m prs.figs.paper_recover"""
import glob
import json

import numpy as np

from .. import settings as S
from .paper_tables import RES, at, load

HERE = RES


def main():
    runs = {}
    for g, r in load("w_ablation", "x_main"):
        c = r["cfg"]
        if c["method"] == S.FIN:
            runs[c["problem"], c["seed"]] = r
    print("## (1) Best full-size grid point per seed")
    for p in ("rw", "l63s", "l96abs_lpf", "l96exp_pff"):
        G = sorted([r for f in glob.glob(str(RES / "u_grid_gpu/*.json")) for r in [json.load(open(f))]
                    if r["cfg"]["problem"] == p and r["cfg"].get("n_div", 1) == 1], key=lambda r: r["cfg"]["seed"])
        s = np.array([r["score"] for r in G], float); phi = np.array(G[0]["phi"])
        o = np.argsort(-s.mean(0)); d = s[:, o[0]] - s[:, o[1]]
        # 他の 4 seed の平均で選んだ点の、残り 1 seed での値（選んだ seed を含む平均は最大値を取る分だけ高く出る）
        loo = np.mean([s[i, int(np.argmax(np.delete(s, i, 0).mean(0)))] for i in range(len(s))])
        print(f"{p:11s} per-seed argmax: {[phi[int(np.argmax(x))].round(3).tolist() for x in s]} | 1st-2nd {d.mean():.1f}±{d.std(ddof=1) / 5 ** .5:.1f} | "
              f"mean-best {s.mean(0).max():.1f}, leave-one-out {loo:.1f}")
    print("\n## (2) Recovery of eliminated candidates")
    for p in ("rw", "l63s", "l96abs_lpf"):
        X = json.load(open(HERE / f"a9_direct_{p}.json"))
        by = {(x["seed"], x["round"]): x for x in X}
        for nm, sel in (("all rounds", lambda x: True), ("rounds 1 to 3", lambda x: x["round"] < 3)):
            L = [x for x in X if not x["kept"] and sel(x)]
            again, better, fin, n_l, dq = 0, 0, 0, 0, []
            for x in L:
                r = runs[p, x["seed"]]; H = r["history"]; h = H[x["round"]]
                b = np.asarray(h["phi"][x["b"]], float); q = x["q"][x["b"]]
                later = [g for g in H if g["round"] > x["round"]]
                n_l += bool(later)
                again += any(np.all(b >= np.asarray(g["lo"]) - 1e-12) and np.all(b <= np.asarray(g["hi"]) + 1e-12) for g in later)
                better += any(max(by[x["seed"], g["round"]]["q"]) >= q for g in later if (x["seed"], g["round"]) in by)
                f = at(r, 10); fin += f >= q; dq.append(f - q)
            print(f"{p:11s} {nm}: eliminated {len(L)} (with later rounds {n_l}) | revisited {again} | matched {better} | "
                  f"matched by final selection {fin} | final minus eliminated, median [quartiles] {np.median(dq):.1f} [{np.percentile(dq, 25):.1f}, {np.percentile(dq, 75):.1f}]")
        # seed ごと: all roundsで見た候補の中の最良（N 粒子 3 反復）と最終選択
        o = []
        for s in range(10):
            m = max(max(x["q"]) for x in X if x["seed"] == s); o.append(at(runs[p, s], 10) - m)
        n = len([1 for x in X]); print(f"{'':11s} final minus best of all candidates, median {np.median(o):.1f}")
        # グリッド最良点が箱の外に出た後で戻るか
        G = [r for f in glob.glob(str(RES / "u_grid_gpu/*.json")) for r in [json.load(open(f))] if r["cfg"]["problem"] == p and r["cfg"].get("n_div", 1) == 1]
        gb = np.array(G[0]["phi"])[int(np.argmax(np.mean([r["score"] for r in G], 0)))]
        out = back = end = 0
        for s in range(10):
            z = [bool(np.all(gb >= np.asarray(h["lo"]) - 1e-9) and np.all(gb <= np.asarray(h["hi"]) + 1e-9)) for h in runs[p, s]["history"]]
            if not all(z):
                out += 1; i = z.index(False); back += any(z[i:]); end += z[-1]
        print(f"{'':11s} best grid point excluded in {out}/10 runs, later revisited in {back}, included in final round in {end}")
    print("\n## (3) Methods using N particles throughout (l63s, cost 10)")
    D = {}
    for g, r in load("u_main", "w_bo"):
        c = r["cfg"]
        if c["problem"] == "l63s" and c["method"] in ("random", "bo_ei"):
            D.setdefault(c["method"], {})[c["seed"]] = r
    a = np.array([at(runs["l63s", s], 10) for s in range(10)])
    for m, R in D.items():
        b = np.array([at(R[s], 10) for s in range(10)])
        print(m, f"median {np.median(b):.1f} (PRS {np.median(a):.1f}), PRS wins {int((a > b).sum())}/10, log_sys median {np.median([R[s]['phi'][0] for s in range(10)]):.2f}")


if __name__ == "__main__":
    main()
