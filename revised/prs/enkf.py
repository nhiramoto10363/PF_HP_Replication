# -*- coding: utf-8 -*-
"""
EnKF（GPU のみ）: 摂動観測の確率的 EnKF（Evensen 1994; Burgers+ 1998）
=====================================================================================
PRS の問題（engine.Problem）で bootstrap PF・LPF と同じように使える。粒子 = アンサンブルのメンバー、粒子数 n = 忠実度。
- 予報: gpu._model_kernels の forecast（モデル + σ_sys のノイズ, 乱数のキーは PF と同じ）。
- スコア: EnKF の対数尤度（ガウス近似の予測分布, Ueno+ 2010 などの EnKF のノイズ推定と同じ量）
    log N(y_t; h̄_t, S_t),  S_t = ρ_yy ∘ cov(h(x_f)) + R,  R = σ_obs² I。h̄_t は予報アンサンブルの h(x) の平均。
- 解析: 摂動観測 y + ε_i（ε_i ~ N(0, R), 乱数のキーは (候補の kbr, t, メンバー, 観測) → CRN で全候補共通）
    x_i ← x_i + (ρ_xy ∘ cov(x_f, h(x_f))) S⁻¹ (y + ε_i − h(x_i))。h は非線形でもよい（|x|・exp(x/6), 確率的 EnKF の通常の扱い）。
- ハイパーパラメータ p = (モデルのもの（sys, obs）, infl, loc)。infl = 予報アンサンブルの偏差に掛ける乗法インフレーション、
  loc = Gaspari–Cohn の局所化の半幅（格子点, 周期的な格子のモデルだけ。0 以下 = 局所化なし）。探索しないものは defaults。
- 推定値（RMSE 用）は解析アンサンブルの平均（PF の重み付き平均に当たる）。
- 計算は CuPy の一括の線形代数（候補ごとに p×p の連立方程式）。fp64（状態の保存は PF と同じ fp32）。
CPU 版はない（結果はすべて GPU, 確認はカルマンフィルタとの比較で行う, tests/test_enkf.py）。
"""
import math

import numpy as np
import cupy as cp
from numba import cuda, uint64

from . import gpu as G

_KENKF = uint64(0x3C6EF372FE94F82B)        # 摂動観測の乱数（リサンプリングの鍵 kbr から派生）


@cuda.jit
def _perturb(E, kbr, t):
    """E[b, s, i] = 標準正規（キー: kbr[b] ^ _KENKF, 時刻 t, メンバー i, 観測 s）。"""
    b = cuda.blockIdx.x
    p = E.shape[1]
    n = E.shape[2]
    tb = G._time_base(kbr[b] ^ _KENKF, t)
    for i in range(cuda.threadIdx.x, n, G.TPB):
        pb = G._part_base(tb, i)
        for s in range(p):
            E[b, s, i] = G._normal_at(pb, s)


def _gaspari_cohn(r):
    """Gaspari & Cohn (1999) 式 (4.10)。r = 距離 / 半幅（c）。r ≥ 2 で 0。"""
    r = cp.abs(r)
    out = cp.zeros_like(r)
    a = r <= 1.0
    b = (r > 1.0) & (r < 2.0)
    ra = r[a]
    out[a] = -0.25 * ra ** 5 + 0.5 * ra ** 4 + 0.625 * ra ** 3 - 5.0 / 3.0 * ra ** 2 + 1.0
    rb = r[b]
    out[b] = (rb ** 5 / 12.0 - 0.5 * rb ** 4 + 0.625 * rb ** 3 + 5.0 / 3.0 * rb ** 2 - 5.0 * rb + 4.0
              - 2.0 / (3.0 * rb))
    return out


class GpuEnKF:
    name = "enkf"
    gpu = True

    def __init__(self, model, infl=1.0, loc=0.0, parallel=None):
        self.model = model
        D = model.dim
        st = int(model.meta.get("obs_stride", 1))
        self.idx = np.asarray(model.meta.get("obs_idx", np.arange(0, D, st)), np.int64)
        self.op = model.meta.get("obs_op", "id")
        assert self.op in ("id", "abs", "exp"), self.op
        assert model.key != "modrsw", "modRSW の観測（u = hu/h など）には未対応"
        self.periodic = bool(model.meta.get("periodic", False))
        self.param_names = tuple(model.param_names) + ("infl", "loc")
        self.defaults = {"infl": float(infl), "loc": float(loc)}
        self.kern = G._model_kernels(model)
        p = len(self.idx)
        # 格子上の距離（周期的なら周期距離）。局所化はこれを loc で割って Gaspari–Cohn に
        d_all = np.arange(D)[:, None] - self.idx[None, :]
        d_oo = self.idx[:, None] - self.idx[None, :]
        if self.periodic:
            d_all = np.minimum(np.abs(d_all), D - np.abs(d_all))
            d_oo = np.minimum(np.abs(d_oo), D - np.abs(d_oo))
        self._dxy = cp.asarray(np.abs(d_all), cp.float64)       # (D, p)
        self._dyy = cp.asarray(np.abs(d_oo), cp.float64)        # (p, p)
        self._idx_cp = cp.asarray(self.idx)
        self.p = p

    def _h(self, x):
        if self.op == "abs":
            return cp.abs(x)
        if self.op == "exp":
            return cp.exp(x / 6.0)
        return x

    def alloc(self, st):
        st.E = cuda.device_array((st.B, self.p, st.n), np.float32)
        st.LLd = cuda.device_array((st.B, st.n), np.float32)    # forecast カーネルの対数尤度（EnKF では使わない）

    def gstep(self, st, t, tsc, ttail, do_est):
        k = self.kern
        B, n = st.B, st.n
        nb = (B * n + G.TPB_F - 1) // G.TPB_F
        k["forecast"][nb, G.TPB_F](st.X, st.P, st.data.obs, t, st.kbf, st.LLd, st.KEYn)
        P = cp.asarray(st.P)                                     # (B, k) fp64
        X = cp.asarray(st.X).astype(cp.float64)                  # (B, D, n)
        xm = X.mean(axis=2, keepdims=True)
        A = (X - xm) * P[:, 2][:, None, None]                    # 乗法インフレーション
        X = xm + A
        HX = self._h(X[:, self._idx_cp, :])                      # (B, p, n)
        hm = HX.mean(axis=2, keepdims=True)
        HA = HX - hm
        den = max(n - 1, 1)
        Pyy = HA @ HA.transpose(0, 2, 1) / den                   # (B, p, p)
        Pxy = A @ HA.transpose(0, 2, 1) / den                    # (B, D, p)
        loc = P[:, 3]
        if self.periodic and bool(cp.any(loc > 0)):
            c = cp.where(loc > 0, loc, cp.inf)[:, None, None]
            rxy = cp.where(cp.isfinite(c), _gaspari_cohn(self._dxy[None] / c), 1.0)
            ryy = cp.where(cp.isfinite(c), _gaspari_cohn(self._dyy[None] / c), 1.0)
            Pxy = Pxy * rxy
            Pyy = Pyy * ryy
        so = P[:, 1]
        S = Pyy + (so * so)[:, None, None] * cp.eye(self.p)[None]
        y = cp.asarray(st.data.obs)[t, self._idx_cp].astype(cp.float64)    # (p,)
        v = y[None, :] - hm[:, :, 0]                             # (B, p)
        L = cp.linalg.cholesky(S)
        sol = cp.linalg.solve(S, v[:, :, None])[:, :, 0]
        ll = (-0.5 * cp.sum(v * sol, axis=1) - cp.sum(cp.log(cp.diagonal(L, axis1=1, axis2=2)), axis=1)
              - 0.5 * self.p * math.log(2.0 * math.pi))
        ll = cp.where(cp.isfinite(ll), ll, -cp.inf)
        if t >= tsc:
            SC = cp.asarray(st.SC)
            SC += ll
        if t >= ttail:
            TL = cp.asarray(st.TL)
            TL += ll
        # 摂動観測
        _perturb[B, G.TPB](st.E, st.kbr, t)
        Eps = cp.asarray(st.E).astype(cp.float64) * so[:, None, None]
        Dv = y[None, :, None] + Eps - HX                         # (B, p, n)
        Z = cp.linalg.solve(S, Dv)
        X = X + Pxy @ Z
        cp.asarray(st.X)[...] = X.astype(cp.float32)            # 同じ配列に書き戻す（CuPy の view 経由）
        if do_est:
            tr = cp.asarray(st.data.truth)[t]
            e = X.mean(axis=2) - tr[None, :]
            SQ = cp.asarray(st.SQ)
            SQ += cp.mean(e * e, axis=1)
