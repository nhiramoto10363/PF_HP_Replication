# -*- coding: utf-8 -*-
"""EnKF（GPU 版のみ, prs/enkf.py）の確認。実行: python -m prs.tests.test_enkf
- RW（線形ガウス）: メンバーが多ければ EnKF の対数尤度・フィルタ平均はカルマンフィルタ（厳密解）に一致する。
- 決定性: 同じ鍵で同じ値、候補の組み合わせ（batch）によらない、CRN で同じ乱数なら同じ φ は同じ値。
- L63・L96（局所化あり・|x| 観測）で有限の値。"""
import math

import numpy as np

from prs.engine import Problem, Space, evaluate
from prs.filters import get_filter
from prs.models import get_model


def kalman_rw(obs, truth, mean0, std0, sys, obs_sd, t_score=0):
    m, P = float(mean0), float(std0) ** 2
    ll, se = 0.0, 0.0
    for t in range(len(obs)):
        P += sys ** 2
        S = P + obs_sd ** 2
        v = obs[t, 0] - m
        if t >= t_score:
            ll += -0.5 * v * v / S - 0.5 * math.log(2 * math.pi * S)
        K = P / S
        m += K * v
        P *= 1 - K
        se += (m - truth[t, 0]) ** 2
    return ll, math.sqrt(se / len(obs))


def _prob(key, filt, T=None, **kw):
    m = get_model(key, **kw.pop("model_kw", {}))
    sp = Space(("sys", "obs"), np.array([0.01, 0.01]), np.array([5.0, 5.0]))
    return Problem(m, get_filter(filt, m, gpu=True, **kw), sp, 1000, seed=0, T=T)


def test_kalman():
    prob = _prob("rw", "enkf", T=300)
    for phi in ([0.15, 0.2], [0.4, 0.1], [0.05, 0.5]):
        kf, kr = kalman_rw(prob.obs, prob.truth, prob.mean0[0], prob.model.init_std, *phi)
        R_ = 8
        ev = evaluate(prob, np.tile(phi, (R_, 1)), 4000, 0, np.arange(R_), crn=False)
        d = ev["score"].mean() - kf
        se = ev["score"].std(ddof=1) / math.sqrt(R_)
        rm = ev["rmse"].mean()
        print(f"  rw {phi}: KF {kf:.3f} EnKF(n=4000) {ev['score'].mean():.3f} ± {se:.3f} (diff {d:+.3f}); "
              f"rmse KF {kr:.4f} EnKF {rm:.4f}")
        assert abs(d) < max(4 * se, 0.5), (phi, d, se)
        assert abs(rm - kr) < 0.01 * kr + 1e-3, (rm, kr)
        # 少ないメンバーでは尤度が下がる（有限アンサンブルの偏り）が、追跡はできる
        ev50 = evaluate(prob, np.tile(phi, (R_, 1)), 50, 0, np.arange(R_), crn=False)
        print(f"     n=50: {ev50['score'].mean():.3f}, rmse {ev50['rmse'].mean():.4f}")
    print("ok enkf kalman")


def test_determinism():
    for key, kw in (("l63", {}), ("l96", dict(loc=4.0)), ("l96abs", dict(model_kw=dict(obs_stride=1)))):
        prob = _prob(key, "enkf", T=200, **kw)
        phi = np.array([[0.3, 1.0], [0.5, 2.0], [0.4, 1.5], [0.3, 1.0]])
        a = evaluate(prob, phi, 100, 3, np.arange(4), crn=False)
        b = evaluate(prob, phi, 100, 3, np.arange(4), crn=False, batch=1)
        c = evaluate(prob, phi[[2, 0]], 100, 3, np.array([2, 0]), crn=False)
        assert np.array_equal(a["score"], b["score"]), (a["score"], b["score"])
        assert np.array_equal(a["score"][[2, 0]], c["score"])
        cr = evaluate(prob, phi, 100, 3, np.arange(4), crn=True)
        assert cr["score"][0] == cr["score"][3]                     # CRN: 同じ φ・同じ乱数
        assert np.all(np.isfinite(a["score"])), a["score"]
        print(f"  {key} {kw}: score {np.round(a['score'], 1).tolist()} rmse {np.round(a['rmse'], 3).tolist()}")
    print("ok enkf determinism")


if __name__ == "__main__":
    test_kalman()
    test_determinism()
