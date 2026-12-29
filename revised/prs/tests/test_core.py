# -*- coding: utf-8 -*-
"""prs の基本テスト（乱数・CRN・スレッド数への不変性・SH のコスト）。
実行: python -m prs.tests.test_core。HPC の job.sh でも冒頭で走らせる。"""
import hashlib
import os
import subprocess
import sys

import numpy as np

from prs import rng as R
from prs.engine import Problem, Space, evaluate, successive_halving
from prs.filters import get_filter
from prs.models import get_model

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _problem(key, N=2000, T=60):
    m = get_model(key)
    sp = Space(("sys", "obs"), np.array([0.05, 0.05]), np.array([1.0, 4.0]))
    return Problem(m, get_filter("bootstrap", m), sp, N, seed=3, T=T)


def test_rng():
    b = R.key_base(5, 1, R.P_FORECAST, -1)
    z = np.empty(101)
    R.fill_normals(b, z)
    assert all(R.normal_at(b, k) == z[k] for k in range(101))
    assert R.key_base(5, 1, R.P_FORECAST, -1) == b
    assert R.key_base(5, 1, R.P_FORECAST, 0) != b
    zz = np.empty(400000)
    R.fill_normals(R.key_base(0, 0, 2, -1), zz)
    assert abs(zz.mean()) < 0.01 and abs(zz.std() - 1) < 0.01
    print("ok rng")


def test_crn():
    pr = _problem("l63")
    ts, to = pr.model.true_params()
    phi = np.array([[ts, to], [ts, to]])
    a = evaluate(pr, phi, 500, 0, [0, 0], crn=True)["score"]
    b = evaluate(pr, phi, 500, 0, [0, 1], crn=False)["score"]
    assert a[0] == a[1], a
    assert b[0] != b[1], b
    c = evaluate(pr, phi[:1], 500, 0, [0], crn=False)["score"]
    assert c[0] == b[0]          # 独立乱数: 候補番号が同じなら単独で走らせても同じ
    print("ok crn")


def test_sh():
    pr = _problem("rw", N=2048, T=300)
    phi = np.column_stack([np.linspace(0.05, 0.5, 16), np.full(16, 0.2)])
    r = successive_halving(pr, phi, 0)
    assert r["cost"] == pr.N * pr.T, r["cost"]
    assert [s[2] for s in r["schedule"]] == [16, 8, 4, 2, 1]
    assert r["schedule"][-1][3] == pr.N
    r2 = successive_halving(pr, phi, 0, prune=False)
    assert r2["schedule"] == [(0, pr.T, 16, pr.N // 16)]
    # tail: 最後の区間の始まりから数えれば最後の区間の増分と一致、M=4 の SH でも M=16 の最後の区間は N 粒子で走る
    r3 = successive_halving(pr, phi, 0, tail_t0=r["schedule"][-1][0])
    assert np.allclose(r3["tail"][r3["winner"]], r3["seg_inc"][-1][r3["winner"]])
    r4 = successive_halving(pr, phi[::4], 0, tail_t0=r["schedule"][-1][0])
    assert r4["schedule"][-1][0] <= r["schedule"][-1][0] and r4["schedule"][-1][3] == pr.N
    print("ok sh")


def test_lpf():
    """LPF: 1 時刻目のスコアは同じ予報アンサンブルの log mean exp なので bootstrap と一致する。つなぎ合わせの重みの和は各点 1。"""
    m = get_model("l96")
    sp = Space(("sys", "obs"), np.array([0.05, 0.05]), np.array([1.0, 4.0]))
    phi = np.array([[0.5, 2.0], [0.3, 1.5]])
    a = evaluate(Problem(m, get_filter("bootstrap", m), sp, 500, seed=1, T=1), phi, 500, 0, [0, 1], crn=True)
    b = evaluate(Problem(m, get_filter("lpf", m, n_loc=4), sp, 500, seed=1, T=1), phi, 500, 0, [0, 1], crn=True)
    assert np.allclose(a["score"], b["score"]), (a["score"], b["score"])
    f = get_filter("lpf", m)
    assert f.mw.sum() == m.dim
    print("ok lpf")


def test_bias():
    """合成データ: y = α + q(u) + (log n − log N)·r(u) + 雑音 から N での最大点（q の最大点）を当てるか。"""
    from prs.search.bias import BiasModel
    sp = Space(("a", "b"), np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    N = 4096
    bm = BiasModel(sp, N)
    g = np.random.default_rng(0)
    q = lambda u: -((u[:, 0] - 0.3) ** 2 + 2 * (u[:, 1] - 0.4) ** 2)
    r = lambda u: 0.5 * u[:, 1]                      # 偏り (log N − log n)·r: 小 n ほど b の大きい方が有利
    for k in range(6):
        U = g.random((16, 2))
        for si, n in enumerate([256, 512, 1024, 2048, 4096]):
            L = 100
            y = q(U) - (np.log(n) - np.log(N)) * r(U) + 0.3 * k + 0.1 * si + g.normal(0, 0.02, 16)
            for c in range(16):
                bm.rows.append(((k, si), U[c], n, L, y[c]))
    assert bm.fit()
    best = bm.argmax(sp.lo, sp.hi, np.random.default_rng(1))
    assert np.allclose(best, [0.3, 0.4], atol=0.05), best
    print("ok bias", np.round(best, 3))


def _digest(key):
    if key == "l96_lpf":
        m = get_model("l96")
        sp = Space(("sys", "obs"), np.array([0.05, 0.05]), np.array([1.0, 4.0]))
        pr = Problem(m, get_filter("lpf", m, jit=0.2), sp, 3000, seed=3, T=40)
    else:
        pr = _problem(key, N=3000, T=40)
    phi = np.array([[0.3, 1.5], [0.5, 2.0], [0.2, 1.0]])
    a = evaluate(pr, phi, 3000, 0, [0, 1, 2], crn=False)
    s = successive_halving(pr, np.tile(phi, (3, 1)) * np.linspace(0.8, 1.2, 9)[:, None], 1)
    h = hashlib.sha256(a["score"].tobytes() + a["rmse"].tobytes() + s["score"].tobytes()).hexdigest()
    return h[:16]


def test_surrogate():
    """仕上げ段階の GP: 雑音のある 2 次の山の最大点を、箱の幅の 1 割以内で当てる。"""
    from prs.search.surrogate import gp_argmax
    rng = np.random.default_rng(0)
    lo, hi, x0 = np.array([0.0, 1.0]), np.array([1.0, 3.0]), np.array([0.3, 2.2])
    X = lo + rng.random((12, 2)) * (hi - lo)
    y = -(((X - x0) / (hi - lo)) ** 2).sum(1) * 100 + rng.normal(0, 1, 12)
    x = gp_argmax(X, y, lo, hi, rng)
    assert np.all(np.abs(x - x0) < 0.1 * (hi - lo)), x
    print("ok surrogate", np.round(x, 3))


def test_threads(counts=(1, 3, 8)):
    """スレッド数を変えた別プロセスで結果がビット単位で一致するか。"""
    out = {}
    for c in counts:
        env = dict(os.environ, NUMBA_NUM_THREADS=str(c), OMP_NUM_THREADS=str(c))
        r = subprocess.run([sys.executable, "-c",
                            "from prs.tests.test_core import _digest; print(_digest('l96'), _digest('l63'), _digest('l96_lpf'))"],
                           cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        out[c] = r.stdout.strip().splitlines()[-1]
    if len(set(out.values())) != 1:
        msg = f"threads differ: {out}"
        if os.environ.get("PRS_THREADS_STRICT", "1") == "1":
            raise AssertionError(msg)
        print("WARN", msg, "(本実験はスレッド数を固定するので続行)")
        return
    print("ok threads", out)


if __name__ == "__main__":
    test_rng()
    test_crn()
    test_sh()
    test_bias()
    test_lpf()
    test_surrogate()
    test_threads()
