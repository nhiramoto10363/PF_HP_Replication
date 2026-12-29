# -*- coding: utf-8 -*-
"""
GP + EI のベイズ最適化
====================================================================
各評価は時刻 0 から全時刻を n = N // n_div 粒子で走らせ（リスタート）、乱数は評価ごとに独立（random search と同じ扱い）。
予算は他の手法と同じコスト（run_cost）で数え、1 評価のコストが予算に入る回数だけ評価する（n_div=1 なら K 回）。
  初期点: LHS で n_init 点（既定 min(max(d+1, 評価数の 1/4), 評価数)）をまとめて評価。
  代理モデル: surrogate.gp_fit（定数平均 + 二乗指数カーネル, 全軸共通の長さ尺度, 雑音比とも格子上の周辺尤度最大）。
  獲得関数: EI。評価に雑音があるので基準は「評価済みの点の事後平均の最大」。箱の中の LHS n_cand 点から EI 最大の点を選ぶ。
  非有限のスコア（発散した評価）は、有限の最小値より（最大 − 最小）だけ下に置き換える（仕上げ段階と同じ扱い）。
  選択: 評価済みの点のうち事後平均が最大の点（3 点未満はスコア最大）。
"""
import math
import time

import numpy as np

from ..engine import evaluate, run_cost
from .core import sample_box
from .surrogate import gp_fit, gp_mean, _cands


def _clean(y):
    y = np.asarray(y, float).copy()
    fin = np.isfinite(y)
    if not fin.any():
        return np.zeros(len(y))
    lo_, hi_ = y[fin].min(), y[fin].max()
    y[~fin] = lo_ - max(hi_ - lo_, 1.0)
    return y


def gp_post(m, X, y, Q):
    """事後平均と（雑音を除いた）事後標準偏差。gp_fit は s2 を返さないのでここで計算する。"""
    U, ls, g = m["U"], m["ls"], m["g"]
    n = len(U)
    K = np.exp(-0.5 * ((U[:, None, :] - U[None, :, :]) ** 2).sum(-1) / ls ** 2) + (g + 1e-9) * np.eye(n)
    L = np.linalg.cholesky(K)
    r = np.asarray(y, float) - m["mu"]
    s2 = max(r @ m["alpha"] / n, 1e-12)
    V = (np.atleast_2d(Q) - m["lo"]) / (m["hi"] - m["lo"])
    Kq = np.exp(-0.5 * ((V[:, None, :] - U[None, :, :]) ** 2).sum(-1) / ls ** 2)
    W = np.linalg.solve(L, Kq.T)
    var = s2 * np.maximum(1.0 - (W * W).sum(0), 1e-12)
    return m["mu"] + Kq @ m["alpha"], np.sqrt(var)


def _ei(mu, sd, best):
    z = (mu - best) / sd
    cdf = 0.5 * (1.0 + np.array([math.erf(v / math.sqrt(2.0)) for v in z]))
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return (mu - best) * cdf + sd * pdf


def bo_ei(prob, budget, n_div=1, n_init=None, n_cand=2048, search_seed=None):
    sp = prob.space
    lo, hi, d = sp.lo, sp.hi, sp.dim
    n = max(1, prob.N // int(n_div))
    c1 = run_cost(prob, 1, n, prob.T)
    n_eval = int(budget // c1)
    if n_init is None:
        n_init = min(n_eval, max(d + 1, n_eval // 4))
    rng = np.random.default_rng([prob.seed if search_seed is None else search_seed, 6000])
    t0 = time.perf_counter()
    X = sample_box(lo, hi, n_init, rng, "lhs")
    ev = evaluate(prob, X, n, 11, np.arange(n_init), crn=False)
    y = np.asarray(ev["score"], float)
    cost = int(ev["cost"])

    def choose(X, y):
        yc = _clean(y)
        if len(yc) < 3:
            return X[int(np.argmax(yc))], None, yc
        m = gp_fit(X, yc, lo, hi)
        return X[int(np.argmax(gp_mean(m, X)))], m, yc

    trace = []
    wall = time.perf_counter() - t0
    for j in range(n_init):                               # 初期点は一括評価なので、経過秒・コストは評価数に比例とみなす
        ph, _, _ = choose(X[:j + 1], y[:j + 1])
        trace.append((cost * (j + 1) // n_init, wall * (j + 1) / n_init, ph.copy()))
    hyp = []
    while len(y) < n_eval:
        ph, m, yc = choose(X, y)
        if m is None:
            q = sample_box(lo, hi, 1, rng, "random")[0]
        else:
            Q = _cands(lo, hi, n_cand, rng)
            mu, sd = gp_post(m, X, yc, Q)
            best = float(np.max(gp_mean(m, X)))
            q = Q[int(np.argmax(_ei(mu, sd, best)))]
            hyp.append((m["ls"], m["g"]))
        ev = evaluate(prob, q[None, :], n, 11, np.array([len(y)]), crn=False)
        X = np.vstack([X, q])
        y = np.append(y, float(ev["score"][0]))
        cost += int(ev["cost"])
        ph, _, _ = choose(X, y)
        trace.append((cost, time.perf_counter() - t0, ph.copy()))
    ph, m, yc = choose(X, y)
    sc = float(np.max(gp_mean(m, X))) if m is not None else float(np.max(yc))
    return dict(phi=ph, score=sc, cost=cost, n=int(n), n_eval=int(len(y)), n_init=int(n_init),
                all_phi=X, all_score=y, hyp=hyp, trace=trace)
