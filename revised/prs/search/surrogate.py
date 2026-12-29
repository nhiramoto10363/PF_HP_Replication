# -*- coding: utf-8 -*-
"""
仕上げ段階の代理モデル
==============================================
N 粒子（同じ粒子数）の評価 (X, y) から、箱 [lo, hi] の中で最良と推定される点を返す。numpy だけで書く（HPC の環境に合わせる）。
  quad_argmax: 2 次曲面の最小二乗。上に凸でない・点が足りない場合は None。
  gp_argmax:   定数平均 + 二乗指数カーネルの GP。長さ尺度と雑音比は格子上の周辺尤度最大で選び、事後平均の最大点を返す。
"""
import numpy as np


def _cands(lo, hi, n, rng):
    d = len(lo)
    u = (np.arange(n)[:, None] + rng.random((n, d))) / n
    for j in range(d):
        rng.shuffle(u[:, j])
    return lo + u * (hi - lo)


def _quad_design(U):
    n, d = U.shape
    cols = [np.ones(n)] + [U[:, j] for j in range(d)] + [U[:, j] * U[:, k] for j in range(d) for k in range(j, d)]
    return np.column_stack(cols)


def quad_argmax(X, y, lo, hi, rng, n_cand=1024):
    X, y = np.atleast_2d(X), np.asarray(y, float)
    d = X.shape[1]
    p = 1 + d + d * (d + 1) // 2
    if len(y) < 2 * p:
        return None
    s = (hi - lo) / 2
    c = (hi + lo) / 2
    beta = np.linalg.lstsq(_quad_design((X - c) / s), y - y.mean(), rcond=None)[0]
    H = np.zeros((d, d))
    i = 1 + d
    for j in range(d):
        for k in range(j, d):
            H[j, k] = H[k, j] = beta[i] * (2 if j == k else 1)
            i += 1
    if np.any(np.linalg.eigvalsh(H) >= 0):            # 上に凸でない → 使わない
        return None
    Q = _cands(lo, hi, n_cand, rng)
    return Q[int(np.argmax(_quad_design((Q - c) / s) @ beta))]


LS_GRID = (0.15, 0.25, 0.4, 0.6, 1.0, 1.6)              # 箱を [0,1]^d にしたときの長さ尺度
G_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)                # 雑音分散 / 信号分散


def gp_fit(X, y, lo, hi):
    U = (np.atleast_2d(X) - lo) / (hi - lo)
    y = np.asarray(y, float)
    n = len(y)
    D2 = ((U[:, None, :] - U[None, :, :]) ** 2).sum(-1)
    one = np.ones(n)
    best = None
    for ls in LS_GRID:
        K0 = np.exp(-0.5 * D2 / ls ** 2)
        for g in G_GRID:
            L = np.linalg.cholesky(K0 + (g + 1e-9) * np.eye(n))
            a1 = np.linalg.solve(L.T, np.linalg.solve(L, one))
            mu = (one @ np.linalg.solve(L.T, np.linalg.solve(L, y))) / (one @ a1)
            r = y - mu
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, r))
            s2 = max(r @ alpha / n, 1e-12)
            nll = 0.5 * n * np.log(s2) + np.log(np.diag(L)).sum()   # s2 を最尤で消した負の対数周辺尤度
            if best is None or nll < best[0]:
                best = (nll, ls, g, mu, alpha)
    _, ls, g, mu, alpha = best
    return dict(U=U, ls=ls, g=g, mu=mu, alpha=alpha, lo=lo, hi=hi)


def gp_mean(m, Q):
    V = (np.atleast_2d(Q) - m["lo"]) / (m["hi"] - m["lo"])
    Kq = np.exp(-0.5 * ((V[:, None, :] - m["U"][None, :, :]) ** 2).sum(-1) / m["ls"] ** 2)
    return m["mu"] + Kq @ m["alpha"]


def gp_argmax(X, y, lo, hi, rng, n_cand=1024):
    if len(y) < 3:
        return None
    m = gp_fit(X, y, lo, hi)
    Q = np.vstack([_cands(lo, hi, n_cand, rng), np.atleast_2d(X)])
    return Q[int(np.argmax(gp_mean(m, Q)))]
