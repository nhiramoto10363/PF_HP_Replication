# -*- coding: utf-8 -*-
"""
BOHB（Falkner et al. 2018）: Hyperband ＋ TPE 型の KDE による候補の選び方
=======================================================================
忠実度 = 粒子数 n。各評価は時刻 0 から全時刻を n 粒子で走らせ（リスタート）、乱数は評価ごとに独立。
予算は粒子ステップ数で数え、PRS と同じ総予算（既定 K·N·T）を使い切ったところで止める。

BOHB settings used here (Falkner et al., 2018)
  η=3（ここでは引数）、random_fraction=1/3、top_n_percent=15、num_samples=64、bandwidth_factor=3、
  min_bandwidth=1e-3、min_points_in_model = d+1、モデルは「d+1+2 点以上ある最大の忠実度」で作る。
  KDE は [0,1]^d に正規化した空間の積ガウス核、帯域は normal reference（1.06·σ·n^{-1/(4+d)}）。
最終的な選択は、最大の忠実度（n = N）で評価した中の最良。N で 1 つも評価していなければ、評価のある最大の忠実度の最良。
"""
import time

import numpy as np

from ..engine import evaluate, run_cost


class _KDE:
    def __init__(self, X, min_bw=1e-3):
        self.X = np.asarray(X, float)
        n, d = self.X.shape
        sd = self.X.std(axis=0, ddof=1) if n > 1 else np.zeros(d)
        self.bw = np.maximum(min_bw, 1.06 * sd * n ** (-1.0 / (4 + d)))

    def pdf(self, x):
        z = (x[None, :] - self.X) / self.bw
        k = np.exp(-0.5 * np.sum(z * z, axis=1)) / np.prod(np.sqrt(2 * np.pi) * self.bw)
        return float(np.mean(k))


def _truncnorm(rng, mu, sd, lo=0.0, hi=1.0, tries=100):
    for _ in range(tries):
        v = rng.normal(mu, sd)
        if lo <= v <= hi:
            return v
    return float(np.clip(mu, lo, hi))


class BOHB:
    def __init__(self, prob, budget=None, eta=3, n_min=None, n_max=None, random_fraction=1 / 3,
                 top_n_percent=15, num_samples=64, bandwidth_factor=3.0, min_bandwidth=1e-3,
                 lo=None, hi=None, search_seed=None):
        self.prob = prob
        sp = prob.space
        self.lo = sp.lo if lo is None else np.asarray(lo, float)
        self.hi = sp.hi if hi is None else np.asarray(hi, float)
        self.d = sp.dim
        self.budget = 10 * run_cost(prob, 1, prob.N, prob.T) if budget is None else int(budget)
        self.eta = eta
        self.n_max = prob.N if n_max is None else int(n_max)
        self.n_min = max(1, self.n_max // eta ** 3) if n_min is None else int(n_min)
        self.s_max = int(np.floor(np.log(self.n_max / self.n_min) / np.log(eta) + 1e-9))
        self.rf, self.q, self.ns = random_fraction, top_n_percent, num_samples
        self.bwf, self.min_bw = bandwidth_factor, min_bandwidth
        self.min_points = self.d + 1
        self.rng = np.random.default_rng([prob.seed if search_seed is None else search_seed, 3000])
        self.obs = {}            # n -> list of (u (d,), score)
        self.cost = 0
        self.n_eval = 0
        self.log = []
        self.trace = []          # 評価のたびに (累積コスト, 経過秒, その時点で選ぶ点 u, その忠実度 n)
        self._t0 = time.perf_counter()

    # -- 候補の選び方 --------------------------------------------------
    def _model_budget(self):
        ok = [n for n, v in self.obs.items() if len(v) >= self.min_points + 2]
        return max(ok) if ok else None

    def _propose(self):
        nb = self._model_budget()
        if nb is None or self.rng.random() < self.rf:
            return self.rng.random(self.d)
        U = np.array([u for u, _ in self.obs[nb]])
        loss = -np.array([s for _, s in self.obs[nb]])
        order = np.argsort(loss)
        n_good = max(self.min_points, (self.q * len(U)) // 100)
        n_bad = max(self.min_points, len(U) - n_good)
        good, bad = U[order[:n_good]], U[order[n_good:n_good + n_bad]]
        if len(bad) < self.min_points:            # hpbandster: 悪い側が少なすぎればモデルを作らない
            return self.rng.random(self.d)
        lg, bg = _KDE(good, self.min_bw), _KDE(bad, self.min_bw)
        best, best_val = None, np.inf
        for _ in range(self.ns):
            c = good[self.rng.integers(len(good))]
            v = np.array([_truncnorm(self.rng, c[j], self.bwf * lg.bw[j]) for j in range(self.d)])
            val = max(1e-32, bg.pdf(v)) / max(1e-32, lg.pdf(v))
            if val < best_val:
                best, best_val = v, val
        return best if best is not None else self.rng.random(self.d)

    # -- 評価 ------------------------------------------------------------
    def _eval(self, U, n):
        phi = self.lo + U * (self.hi - self.lo)
        ids = np.arange(self.n_eval, self.n_eval + len(U))
        ev = evaluate(self.prob, phi, n, 7, ids, crn=False)
        self.n_eval += len(U)
        self.cost += ev["cost"]
        for u, s in zip(U, ev["score"]):
            self.obs.setdefault(n, []).append((u.copy(), float(s)))
        self.log.append((n, len(U)))
        nb = self.n_max if self.n_max in self.obs else max(self.obs)
        u, _ = max(self.obs[nb], key=lambda r: r[1])
        self.trace.append((int(self.cost), time.perf_counter() - self._t0, self.lo + u * (self.hi - self.lo), int(nb)))
        return ev["score"]

    def run(self):
        T, eta = self.prob.T, self.eta
        while True:
            for s in range(self.s_max, -1, -1):
                m = int(np.ceil((self.s_max + 1) / (s + 1) * eta ** s))
                U = np.array([self._propose() for _ in range(m)])
                for i in range(s + 1):
                    n_i = max(1, int(round(self.n_max * eta ** (-(s - i)))))
                    if self.cost + run_cost(self.prob, len(U), n_i, T) > self.budget:
                        return self._result()
                    sc = self._eval(U, n_i)
                    keep = int(np.floor(len(U) / eta))
                    if i < s and keep >= 1:
                        U = U[np.argsort(-sc, kind="stable")[:keep]]
                    elif i < s:
                        break

    def _result(self):
        if not self.obs:
            return dict(phi=None, score=-np.inf, cost=self.cost, n_eval=0, log=self.log)
        nb = self.n_max if self.n_max in self.obs else max(self.obs)
        u, s = max(self.obs[nb], key=lambda r: r[1])
        return dict(phi=self.lo + u * (self.hi - self.lo), score=s, n_sel=nb, cost=int(self.cost),
                    n_eval=self.n_eval, log=self.log, trace=self.trace)


def bohb(prob, **kw):
    return BOHB(prob, **kw).run()
