# -*- coding: utf-8 -*-
"""GPU 版（prs/gpu.py）のテスト。実行: python -m prs.tests.test_gpu（PF_hyperparameter/ で, GPU のある機械）。
1. 乱数: GPU の一様乱数が rng.uniform の上位 24 bit と一致する。
2. 同じ乱数で CPU と並べて走らせると、最初の数時刻はスコアがほぼ一致する（手順・乱数の連番が同じ）。
3. GPU 上の決定性: 同じ計算を 2 回 → 同じ値。候補の組み合わせ・batch によらず候補ごとに同じ値。CRN で同じ値。
4. 分布の一致: 独立な反復のスコアの平均・RMSE が CPU 版と（標準誤差の範囲で）一致する。
5. successive_halving: 区間・粒子数の予定が CPU 版と同じ。"""
import numpy as np
from numba import cuda

from prs import gpu as G
from prs import rng as R
from prs import settings as S
from prs.engine import Problem, Space, evaluate, init_cloud, keys, successive_halving
from prs.filters import get_filter
from prs.models import get_model

PTS = {"rw": (0.2, 0.3), "l63": (0.4, 0.9), "l96": (0.713, 3.35), "l96_lpf": (0.5, 2.5), "l96exp_pff": (0.0, -2.0)}


def _pair(pn, T=None, N=None):
    st = S.PROBLEMS[pn]
    m = get_model(st["model"])
    sp = Space(tuple(st.get("names", m.param_names)), np.array(st["lo"], float), np.array(st["hi"], float))
    N = st["N"] if N is None else N
    mk = lambda gpu: Problem(m, get_filter(st["filter"], m, gpu=gpu, **st.get("filter_kw", {})), sp, N,
                             seed=0, T=T, t_score=min(100, (T or 10 ** 9) // 2))
    return mk(False), mk(True)


@cuda.jit
def _u24(kb, out):
    i = cuda.grid(1)
    if i < out.shape[0]:
        out[i] = G._unif24(kb, i)


def test_rng():
    kb = R.key_base(3, 1, R.P_FORECAST, -1)
    out = cuda.device_array(1000, np.float32)
    _u24[8, 128](kb, out)
    g = out.copy_to_host().astype(np.float64)
    c = np.array([np.floor(R.uniform(kb, i) * 2 ** 24) / 2 ** 24 for i in range(1000)])
    assert np.array_equal(g, c)
    print("ok gpu rng")


def test_paired(steps=5):
    """同じキーで 1 時刻ずつ: スコアの相対差 < 1e-6（少ない粒子数なら選択も一致する）。"""
    for pn, n in (("rw", 200), ("l63", 200), ("l96", 200), ("l96_lpf", 200)):
        pc, pg = _pair(pn)
        P = pc.params(np.array([PTS[pn]]))
        kb = [keys(0, 0, p, [0], True) for p in (R.P_INIT, R.P_FORECAST, R.P_RESAMPLE)]
        X = init_cloud(pc, 1, n, kb[0])
        st = G._State(pg, P, *kb, n)
        sc = 0.0
        for t in range(steps):
            s, _ = pc.filter.step(X, P, pc.obs[t], t, kb[1], kb[2])
            sc += s[0]
            st.run(t, t + 1, 0, G._TAIL_NONE)
        g = st.SC.copy_to_host()[0]
        assert abs(g - sc) < 1e-6 * abs(sc) + 1e-3, (pn, g, sc)
    print("ok gpu paired with cpu")


def test_determinism():
    for pn in ("l63", "l96_lpf"):
        _, pg = _pair(pn, T=300)
        phi = np.array([PTS[pn], (0.3, 1.0), PTS[pn], (0.6, 2.0)])
        a = evaluate(pg, phi, 400, 1, [0, 1, 2, 3], crn=False)
        b = evaluate(pg, phi, 400, 1, [0, 1, 2, 3], crn=False)
        c = evaluate(pg, phi[[2, 0]], 400, 1, [2, 0], crn=False, batch=1)
        d = evaluate(pg, phi[[0, 2]], 400, 1, [0, 0], crn=True)
        assert np.array_equal(a["score"], b["score"]) and np.array_equal(a["rmse"], b["rmse"], equal_nan=True)
        assert c["score"][0] == a["score"][2] and c["score"][1] == a["score"][0]
        assert d["score"][0] == d["score"][1]
        r1 = successive_halving(pg, phi, 2, recount=True, tail_t0=150)
        r2 = successive_halving(pg, phi, 2, recount=True, tail_t0=150)
        assert np.array_equal(r1["score"], r2["score"]) and r1["winner"] == r2["winner"]
    print("ok gpu determinism")


def test_distribution(reps=16):
    """独立な反復: 平均スコアの差 < 4 標準誤差、RMSE の差 < 4 標準誤差。"""
    for pn in ("rw", "l63", "l96", "l96_lpf"):
        pc, pg = _pair(pn, T=600 if pn.startswith("l96") else None)
        phi = np.tile(PTS[pn], (reps, 1))
        a = evaluate(pc, phi, pc.N, 9100, np.arange(reps), crn=False)
        b = evaluate(pg, phi, pg.N, 9100, np.arange(reps), crn=False)
        for k in ("score", "rmse"):
            d = b[k].mean() - a[k].mean()
            se = np.sqrt(a[k].var(ddof=1) / reps + b[k].var(ddof=1) / reps)
            assert abs(d) < 4 * se, (pn, k, d, se)
        print(f"  {pn}: score cpu {a['score'].mean():.1f} gpu {b['score'].mean():.1f}, "
              f"rmse cpu {a['rmse'].mean():.4f} gpu {b['rmse'].mean():.4f}")
    print("ok gpu distribution")


def test_sh_schedule():
    for pn in ("l63", "l96_lpf"):
        pc, pg = _pair(pn, T=400)
        st = S.PROBLEMS[pn]
        rng = np.random.default_rng(0)
        phi = np.column_stack([rng.uniform(st["lo"][k], st["hi"][k], st["M"]) for k in range(2)])
        a = successive_halving(pc, phi, 1)
        b = successive_halving(pg, phi, 1)
        assert a["schedule"] == b["schedule"] and a["cost"] == b["cost"]
    print("ok gpu sh schedule")


def test_pff():
    """PFF: 同じキーで 3 時刻並べてスコアの相対差 < 1e-4（fp32 の flow 50 反復）、GPU 上の決定性、予算の計算時間モデル。"""
    from prs.engine import run_cost, sh_cost
    pc, pg = _pair("l96exp_pff", T=3)
    phi = np.array([PTS["l96exp_pff"], (1.0, -2.5), (-1.0, -1.5)])
    a = evaluate(pc, phi, 20, 0, [0, 1, 2], crn=True)["score"]
    b = evaluate(pg, phi, 20, 0, [0, 1, 2], crn=True)["score"]
    assert np.all(np.abs(a - b) < 1e-4 * np.abs(a)), (a, b)
    _, pg = _pair("l96exp_pff", T=60)
    c = evaluate(pg, phi, 30, 1, [0, 1, 2], crn=False)
    d = evaluate(pg, phi[[1]], 30, 1, [1], crn=False)
    assert c["score"][1] == d["score"][0]
    e = evaluate(pg, phi, 30, 1, [0, 1, 2], crn=False)
    assert np.array_equal(c["score"], e["score"])
    c0, c1, c2 = pg.filter.cost_coef
    assert run_cost(pg, 2, 50, 10) == 2 * 10 * int(round(c0 + c1 * 50 + c2 * 50 * 50))
    r = successive_halving(pg, np.tile(phi, (3, 1)), 0)
    assert r["cost"] == sh_cost(pg, 9)
    print("ok gpu pff")


if __name__ == "__main__":
    test_rng()
    test_paired()
    test_determinism()
    test_sh_schedule()
    test_pff()
    test_distribution()
