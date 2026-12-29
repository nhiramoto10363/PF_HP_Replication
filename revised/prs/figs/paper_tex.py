"""Numerical rows of Tables 2–5 and A1–C1 in the revised manuscript."""
from . import OUT as OUTPUT
import collections
import glob
import json

import numpy as np
from scipy.stats import wilcoxon

from .. import settings as S
from .paper_tables import RES, at, load

OUT = OUTPUT / "tables"
HERE = RES
F = S.FIN
NAME = {"rw": "RandomWalk", "l63s": "Lorenz-63", "l96abs_lpf": "Lorenz-96 $|x|$, LPF (2)", "l96exp_pff": "Lorenz-96 exp, PFF (2)",
        "modrsw_lpf3": "Shallow water, LPF (3)", "l96abs_lpf5": "Lorenz-96 $|x|$, LPF (5)",
        "l96exp_pff5": "Lorenz-96 exp, PFF (5)", "modrsw_lpf5": "Shallow water, LPF (5)"}
PROBS = list(NAME)
BASE = ["sha_restart", "sha_wide", "bohb", "random", "bo_ei", "bo_ei4"]
REPS = 5


def num(v, d):
    return "$-\\infty$" if v == -np.inf else f"${v:.{d}f}$"


def test(a, b):
    d = a - b
    d = d[np.isfinite(d)]
    p = wilcoxon(d).pvalue if len(d) >= 3 and np.any(d != 0) else 1.0
    return d, p


def collect():
    D = collections.defaultdict(dict)
    for g, r in load("u_main", "u_main_highd", "w_ablation", "w_ablation_swm", "x_main", "x_ablation", "x_ablation_swm",
                     "w_bo", "w_bo_highd", "x_sha", "x_sha_swm"):
        c = r["cfg"]
        if c["method"].startswith("sha") and c.get("budget_rounds", 10) != 10:
            continue
        D[c["problem"], c["method"]][c["seed"]] = r
    return D


def vec(D, p, m, k=10, key="eval_score"):
    return np.array([at(D[p, m][s], k, key) for s in range(10)])


def t_main(D):
    G = collections.defaultdict(list)
    for f in glob.glob(str(RES / "u_grid_gpu/*.json")):
        r = json.load(open(f))
        G[r["cfg"]["problem"], r["cfg"].get("n_div", 1) == 1].append(r)
    L = []
    for key, head, d_of in (("eval_score", "Score (larger is better)", lambda p: 1 if p in ("rw", "l63s") else 0),
                            ("eval_rmse", "RMSE (smaller is better)", lambda p: 4 if p == "rw" or "modrsw" in p else 3)):
        L.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{head}}}}}\\\\")
        for p in PROBS:
            a = vec(D, p, F, key=key)
            meds = [np.median(vec(D, p, m, key=key)) for m in [F] + BASE]
            best = max(meds) if key == "eval_score" else min(meds)
            cells = []
            for m, md in zip([F] + BASE, meds):
                mark = ""
                if m != F:
                    d, q = test(a, vec(D, p, m, key=key))
                    if q < 0.05:
                        good = np.median(d) > 0 if key == "eval_score" else np.median(d) < 0
                        mark = "$^{*}$" if good else "$^{\\dagger}$"
                x = num(md, d_of(p))
                cells.append((f"\\boldmath{x}" if md == best else x) + mark)
            g = "--"
            if (p, True) in G:
                s = np.array([r["score"] for r in G[p, True]], float).mean(0)
                e = np.array([r["rmse"] for r in G[p, True]], float).mean(0)
                g = num(s.max() if key == "eval_score" else e[int(np.argmax(s))], d_of(p))
            L.append(f"{NAME[p]} & " + " & ".join(cells) + f" & {g} \\\\")
        if key == "eval_score":
            L.append("\\midrule")
    N = []
    for p in PROBS[:4]:
        s = np.array([r["score"] for r in G[p, True]], float).mean(0); e = np.array([r["rmse"] for r in G[p, True]], float).mean(0)
        s2 = np.array([r["score"] for r in G[p, False]], float); n = {r["n"] for r in G[p, False]}
        lo = min(n); s2 = np.array([r["score"] for r in G[p, False] if r["n"] == lo], float).mean(0)
        e2 = np.array([r["rmse"] for r in G[p, False] if r["n"] == lo], float).mean(0)
        i, j = int(np.argmax(s)), int(np.argmax(np.where(np.isfinite(s2), s2, -np.inf)))
        d = 1 if p in ("rw", "l63s") else 0
        N.append(f"{NAME[p]} & {S.PROBLEMS[p]['N']} & {lo} & {num(s[i], d)} & {num(s[j], d)} & {num(s2[i], d)} & {num(s2[j], d)} & "
                 f"{e[i]:.3f} & {e[j]:.3f} & {e2[i]:.3f} & {e2[j]:.3f} \\\\")
    return L, N


def t_reach(D):
    """First integer cost at which the threshold holds through cost 10."""
    rows = []
    for p in PROBS:
        medians = [np.median(vec(D, p, F, k)) for k in range(1, 11)]
        cells = []
        for m in BASE:
            threshold = np.median(vec(D, p, m))
            cells.append(next((str(i + 1) for i in range(10)
                               if all(v >= threshold for v in medians[i:])), "--"))
        rows.append(NAME[p] + " & " + " & ".join(cells) + r" \\")
    return rows


def t_abl(D):
    lab = {"prs_fin_noSH": "no reallocation", "prs_fin_noCont": "restart instead of continuation", "prs_fin_noRefine": "no region update",
           "prs_fin_noRecount": "cumulative scoring", "prs_fin_noPolish": "no final $N$-particle runs", "prs_fin_noCRN": "independent random numbers"}
    L = []
    for i, p in enumerate(("rw", "l63s", "l96abs_lpf", "modrsw_lpf3")):
        if i:
            L.append("\\midrule")
        for m in S.FIN_ABLATIONS:
            c = []
            for k in (2, 5, 10):
                d, q = test(vec(D, p, F, k), vec(D, p, m, k))
                dg = 1 if p == "rw" else 0
                c.append(f"${d.mean():+.{dg}f}\\pm{d.std(ddof=1) / np.sqrt(len(d)):.{dg}f}$" + ("$^{*}$" if q < 0.05 else ""))
            L.append(f"{NAME[p] if m == S.FIN_ABLATIONS[0] else ''} & {lab[m]} & " + " & ".join(c) + " \\\\")
    return L


def t_elim(D):
    L = []
    for p in ("rw", "l63s", "l96abs_lpf"):
        X = json.load(open(HERE / f"a9_direct_{p}.json"))
        lo = np.array([x["loss"] for x in X])
        G = np.array([r["score"] for f in glob.glob(str(RES / "u_grid_gpu/*.json")) for r in [json.load(open(f))]
                      if r["cfg"]["problem"] == p and r["cfg"].get("n_div", 1) == 1], float)
        o = np.argsort(-G.mean(0))[:10]
        # 落ちた最良候補: その点が後のラウンドの箱に含まれたか、後のラウンドに同等以上の候補があったか（paper_recover.py と同じ定義）
        by = {(x["seed"], x["round"]): x for x in X}
        E = [x for x in X if not x["kept"]]; box = eq = 0
        for x in E:
            H = D[p, F][x["seed"]]["history"]; b = np.asarray(H[x["round"]]["phi"][x["b"]], float); q = x["q"][x["b"]]
            later = [g for g in H if g["round"] > x["round"]]
            box += any(np.all(b >= np.asarray(g["lo"]) - 1e-12) and np.all(b <= np.asarray(g["hi"]) + 1e-12) for g in later)
            eq += any(max(by[x["seed"], g["round"]]["q"]) >= q for g in later if (x["seed"], g["round"]) in by)
        d = 1 if p != "l96abs_lpf" else 0
        L.append(f"{NAME[p]} & {len(X)} & {np.mean([x['kept'] for x in X]):.2f} & {np.mean([x['drop1'] for x in X]):.2f} & "
                 f"{np.mean([x['rank_w'] < 3 for x in X]):.2f} & {np.median(lo):.{d}f} & {np.percentile(lo, 90):.{d}f} & "
                 f"{G[:, o].std(0, ddof=1).mean():.1f} & {box}/{len(E)} & {eq}/{len(E)} \\\\")
    return L


def t_gp(D):
    Y = collections.defaultdict(dict)
    for _, r in load("y_gp", "y_gp_swm"):
        c = r["cfg"]
        Y[c["problem"], c["gamma"], c["psi"]][c["seed"]] = r
    L = []
    for g in S.Y_GAMMA:
        for s in S.Y_PSI:
            c = []
            for p in ("rw", "l63s", "l96abs_lpf", "modrsw_lpf3"):
                d = 1 if p in ("rw", "l63s") else 0
                if (g, s) == (S.GAMMA, S.PSI):
                    c.append(num(np.median(vec(D, p, F)), d))
                elif (p, g, s) in Y:
                    c.append(num(np.median([at(Y[p, g, s][i], 10) for i in range(10)]), d))
                else:
                    c.append("--")
            L.append(f"${g}$ & ${s}$ & " + " & ".join(c) + " \\\\")
    return L


def t_enkf():
    def best(v):
        s, r = np.array(v["score"], float), np.array(v["rmse"], float)
        s = np.where(np.isfinite(s), s, -np.inf).mean(0)
        r = np.where(np.isfinite(r).all(0), r.mean(0), np.inf)
        i = int(np.argmax(s))
        return s[i], r[i], r.min()
    L = []
    E = json.load(open(RES / "enkf_l63_gpu/l63s.json"))["runs"]
    for k, lab in (("pf_n4096", "Bootstrap filter, $n=4096$"), ("enkf_n32", "EnKF, $n=32$"), ("enkf_n256", "EnKF, $n=256$"), ("enkf_n4096", "EnKF, $n=4096$")):
        s, r, m = best(E[k]); L.append(f"{'Lorenz-63' if k[0] == 'p' else ''} & {lab} & {num(s, 1)} & {r:.3f} & {m:.3f} \\\\")
    for p, f in (("l96abs_lpf", "LPF, $n=1000$"), ("l96exp_pff", "PFF, $n=100$")):
        L.append("\\midrule")
        R = [r for g in glob.glob(str(RES / "u_grid_gpu/*.json")) for r in [json.load(open(g))] if r["cfg"]["problem"] == p and r["cfg"].get("n_div", 1) == 1]
        s, r, m = best(dict(score=[x["score"] for x in R], rmse=[x["rmse"] for x in R]))
        L.append(f"{NAME[p].split(',')[0]} & {f} & {num(s, 0)} & {r:.3f} & {m:.3f} \\\\")
        E = json.load(open(RES / f"enkf_l96_gpu/{p}.json"))["runs"]
        for k in E:
            s, r, m = best(E[k]); L.append(f" & EnKF, $n={k.split('_n')[1]}$ & {num(s, 0)} & {r:.3f} & {m:.3f} \\\\")
    return L


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = collect()
    m, n = t_main(D)
    for k, L in dict(main=m, nnm=n, reach=t_reach(D), ablation=t_abl(D), elim=t_elim(D), gp=t_gp(D), enkf=t_enkf()).items():
        (OUT / f"{k}.tex").write_text("\n".join(L) + "\n")
        print(f"== {k}\n" + "\n".join(L))


if __name__ == "__main__":
    main()
