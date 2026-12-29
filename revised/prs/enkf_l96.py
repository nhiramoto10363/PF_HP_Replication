# -*- coding: utf-8 -*-
"""L96 の非線形観測（l96abs_lpf: |x| 全成分・LPF、l96exp_pff: exp(x/6) 偶数成分・PFF）で、調整した EnKF と比べる。GPU のみ。
- EnKF: (σ_sys, σ_obs, 乗法インフレーション, Gaspari–Cohn の局所化の半幅) の格子で調整。メンバー数 n = 100, 1000。5 seed・独立乱数・t_score = T_SCORE。
- LPF・PFF の側は u_grid（10×10, N 粒子, 5 seed）の結果を読む（走らせ直さない）。
注意: l96exp_pff の PFF は σ_sys = 0.3・σ_obs = 0.1 を固定して (log α, log Δs) を探索している。EnKF は σ_sys・σ_obs も調整する（EnKF に有利な扱い）。
スコアはそれぞれのフィルタの予測対数尤度（EnKF はガウス近似）なので、フィルタ間の比較は RMSE を主に見る。
実行: PRS_BACKEND=gpu python -m prs.enkf_l96 → prs/results/enkf_l96_gpu/<問題>.json"""
import glob
import itertools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PRS_BACKEND", "gpu")
import numpy as np

from . import settings as S
from .engine import Problem, Space, evaluate
from .filters import get_filter
from .models import get_model

RES = Path(__file__).resolve().parent / "results"
OUT = RES / "enkf_l96_gpu"
INFL = [1.0, 1.02, 1.05, 1.1, 1.2]
LOC = [2.0, 4.0, 8.0, 16.0]
AX = {"l96abs_lpf": (np.linspace(0.1, 1.5, 6), np.linspace(0.5, 4.0, 6)),
      "l96exp_pff": (np.linspace(0.1, 1.0, 6), np.array([0.05, 0.1, 0.2, 0.4, 0.8]))}
NS = (100, 1000)


def summary(k, phi, s, r):
    s = np.array(s, float); r = np.array(r, float)
    s[~np.isfinite(s)] = -np.inf
    ms, mr = s.mean(0), np.where(np.isfinite(r).all(0), r.mean(0), np.inf)
    i, j = int(np.argmax(ms)), int(np.argmin(mr))
    print(f"  {k:12s} best score {ms[i]:.1f}±{s[:, i].std(ddof=1) / np.sqrt(len(s)):.1f} at {np.round(phi[i], 3).tolist()} (rmse {mr[i]:.4f})"
          f" | best rmse {mr[j]:.4f}±{r[:, j].std(ddof=1) / np.sqrt(len(r)):.4f} at {np.round(phi[j], 3).tolist()} (score {ms[j]:.1f})"
          f" | non-finite cells {int((~np.isfinite(ms)).sum())}/{len(ms)}", flush=True)


def run(pname):
    st = S.PROBLEMS[pname]
    a_sys, a_obs = AX[pname]
    out = dict(problem=pname, N=st["N"], names=["sys", "obs", "infl", "loc"], sys=a_sys.tolist(), obs=a_obs.tolist(), infl=INFL, loc=LOC,
               seeds=S.GRID_SEEDS, t_score=S.T_SCORE, runs={})
    g4 = np.array(list(itertools.product(a_sys, a_obs, INFL, LOC)))
    t0 = time.time()
    for n in NS:
        m = get_model(st["model"], **st.get("model_kw", {}))
        prob = Problem(m, get_filter("enkf", m, gpu=True), Space(("sys", "obs", "infl", "loc"), g4.min(0), g4.max(0)), st["N"],
                       seed=0, t_score=S.T_SCORE)
        sc, rm = [], []
        for r in S.GRID_SEEDS:
            e = evaluate(prob, g4, n, 8000 + r, np.arange(len(g4)), False, batch=48)
            sc.append(e["score"]); rm.append(e["rmse"])
        out["runs"][f"enkf_n{n}"] = dict(phi=g4.tolist(), score=np.array(sc).tolist(), rmse=np.array(rm).tolist())
        print(pname, "enkf", n, f"{time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f"{pname}.json", "w"))
    G = [json.load(open(f)) for f in glob.glob(str(RES / f"u_grid_gpu/grid_{pname}_*.json"))]
    G = [g for g in G if g["cfg"].get("n_div", 1) == 1]
    summary(f"{st['filter']}_n{st['N']}", np.array(G[0]["phi"]), [g["score"] for g in G], [g["rmse"] for g in G])
    for k, v in out["runs"].items():
        summary(k, np.array(v["phi"]), v["score"], v["rmse"])


if __name__ == "__main__":
    for p in ("l96abs_lpf", "l96exp_pff"):
        run(p)
