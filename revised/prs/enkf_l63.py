# -*- coding: utf-8 -*-
"""L63（旧設定 l63・疎な観測 l63s）で、調整した EnKF と bootstrap PF を比べる。GPU のみ。
- EnKF: (σ_sys, σ_obs, 乗法インフレーション) の格子で調整。メンバー数 n = 32, 256, N。局所化なし（状態 3 次元・全成分を観測）。
- PF: 同じ (σ_sys, σ_obs) の格子を N 粒子で。
どちらも 5 seed（GRID_SEEDS = 乱数の rnd）・独立乱数・t_score = T_SCORE。スコアはそれぞれのフィルタの予測対数尤度、RMSE は推定値と真値。
σ_sys の範囲は問題の探索範囲より上に広げてある（EnKF はモデル誤差を大きめに取る方がよいことがあるので、EnKF に不利にしない）。
実行: PRS_BACKEND=gpu python -m prs.enkf_l63→ prs/results/enkf_l63_gpu/<問題>.json"""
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

OUT = Path(__file__).resolve().parent / "results" / "enkf_l63_gpu"
INFL = [1.0, 1.02, 1.05, 1.1, 1.2, 1.4]
AX = {"l63": (("sys", "obs"), np.linspace(0.1, 1.5, 8), np.linspace(0.5, 1.4, 7)),
      "l63s": (("log_sys", "obs"), np.linspace(-4.0, 0.0, 9), np.linspace(0.5, 2.0, 7))}


def run(pname):
    st = S.PROBLEMS[pname]
    names, a_sys, a_obs = AX[pname]
    N = st["N"]
    out = dict(problem=pname, N=N, names=list(names), sys=a_sys.tolist(), obs=a_obs.tolist(), infl=INFL, seeds=S.GRID_SEEDS,
               t_score=S.T_SCORE, runs={})

    def ev(filt, phis, n, nm):
        m = get_model(st["model"], **st.get("model_kw", {}))
        phis = np.asarray(phis, float)
        sp = Space(nm, phis.min(0), phis.max(0))
        prob = Problem(m, get_filter(filt, m, gpu=True), sp, N, seed=0, t_score=S.T_SCORE)
        sc, rm = [], []
        for r in S.GRID_SEEDS:
            e = evaluate(prob, phis, n, 8000 + r, np.arange(len(phis)), False, batch=64)
            sc.append(e["score"]); rm.append(e["rmse"])
        return np.array(sc), np.array(rm)

    t0 = time.time()
    g2 = list(itertools.product(a_sys, a_obs))
    sc, rm = ev("bootstrap", g2, N, names)
    out["runs"][f"pf_n{N}"] = dict(phi=g2, score=sc.tolist(), rmse=rm.tolist())
    print(pname, "pf", N, f"{time.time() - t0:.0f}s", flush=True)
    g3 = list(itertools.product(a_sys, a_obs, INFL))
    for n in (32, 256, N):
        sc, rm = ev("enkf", g3, n, names + ("infl",))
        out["runs"][f"enkf_n{n}"] = dict(phi=g3, score=sc.tolist(), rmse=rm.tolist())
        print(pname, "enkf", n, f"{time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / f"{pname}.json", "w"))
    for k, v in out["runs"].items():
        s = np.array(v["score"], float); r = np.array(v["rmse"], float)
        s[~np.isfinite(s)] = -np.inf
        ms, mr = s.mean(0), np.where(np.isfinite(r).all(0), r.mean(0), np.inf)
        i, j = int(np.argmax(ms)), int(np.argmin(mr))
        print(f"  {k:12s} best score {ms[i]:.1f}±{s[:, i].std(ddof=1) / np.sqrt(len(s)):.1f} at {np.round(v['phi'][i], 3).tolist()} (rmse {mr[i]:.4f})"
              f" | best rmse {mr[j]:.4f} at {np.round(v['phi'][j], 3).tolist()} (score {ms[j]:.1f})", flush=True)


if __name__ == "__main__":
    for p in ("l63s", "l63"):
        run(p)
