# -*- coding: utf-8 -*-
"""
GPU 版（numba.cuda + CuPy, 粒子の状態は fp32, スコアの累積は fp64）
=====================================================================
CPU 版（engine.evaluate / successive_halving, filters.*）と同じ計算を GPU で行う。探索手法（search/*）は変えない:
engine の 2 関数が、フィルタが GPU 版（filter.gpu = True）なら下の evaluate / successive_halving を呼ぶ。

- 粒子は (B, D, n) の配列で GPU 上に置いたまま。ホストに戻すのは区間の終わりのスコアだけ。
- 乱数のキーは rng.py と同じ（splitmix64, (seed, round, 用途, 候補, t, 粒子, 連番)）。CRN の作りは同じ。
  一様乱数は rng.uniform の上位 24 bit（fp32）、systematic のオフセットだけ 53 bit（rng.uniform と同じ値）。正規乱数は Box–Muller（連番 2p, 2p+1 の組）。
- CPU 版とはビット一致しない（fp32・演算順）。分布が一致することを tests/test_gpu.py で確かめる。
  GPU 上では決定的（同じ版・同じ GPU なら同じ値, 候補の組み合わせ・batch によらず候補ごとに同じ値）。
- 1 時刻: ① 予報＋対数尤度（1 粒子 1 スレッド, 全候補まとめて）② 第 1 成分で並べる（cupy.argsort）
  ③ 1 候補 1 ブロック: max・Σw（fp64）・スコア・重み付き平均（RMSE）・累積和・systematic。
  LPF は ① → logmeanexp（予測スコア）→ (候補, ブロック) ごとに 1 ブロックで温度づけ＋リサンプリング → つなぎ合わせ。
Set CUDA_HOME to the CUDA toolkit directory if it is outside the default search path.
"""
import math
import os


def _blocking_sync():
    """GPU の完了待ちをスピンでなくスリープにする（CPU を他の作業に空けるため）。
    プライマリコンテキストを作る前に CU_CTX_SCHED_BLOCKING_SYNC を立てる（numba・CuPy とも同じコンテキストを使う）。
    計算結果には影響しない。PRS_GPU_SPIN=1 で従来どおり（スピン）。"""
    if os.environ.get("PRS_GPU_SPIN") == "1":
        return
    import ctypes
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        if lib.cuInit(0) == 0:
            lib.cuDevicePrimaryCtxSetFlags_v2(0, 4)    # CU_CTX_SCHED_BLOCKING_SYNC（デバイス 0）
    except OSError:
        pass


_blocking_sync()

import numpy as np  # noqa: E402
import cupy as cp  # noqa: E402
from numba import cuda, float32, float64, int32, uint64  # noqa: E402

from . import rng as R  # noqa: E402

TPB = 256           # 1 候補 1 ブロックのカーネルのスレッド数
TPB_F = 128         # 予報カーネル（1 粒子 1 スレッド）
TPB_PFF = 1024      # PFF の解析（1 候補 1 ブロック。粒子の対の和の待ち時間を隠すため多めに）
LPF_PW = 1024       # LPF のブロック内の並べ替え（共有メモリ）の上限 = 1 候補の粒子数の上限

_GOLD = uint64(0x9E3779B97F4A7C15)
_M1 = uint64(0xBF58476D1CE4E5B9)
_M2 = uint64(0x94D049BB133111EB)
_KP = uint64(0xD1B54A32D192ED03)
_KT = uint64(0xA24BAED4963EE407)
_KJIT = uint64(0x5BD1E9955BD1E995)
_EPS24 = float32(5.9604645e-08)       # 2^-24
_TWO_PI32 = float32(6.2831855)
_LOG2PI = math.log(2.0 * math.pi)
_TAIL_NONE = 1 << 60


# =====================================================================
# 乱数（rng.py と同じキー）
# =====================================================================
@cuda.jit(device=True, inline=True)
def _mix64(z):
    z = (z ^ (z >> uint64(30))) * _M1
    z = (z ^ (z >> uint64(27))) * _M2
    return z ^ (z >> uint64(31))


@cuda.jit(device=True, inline=True)
def _time_base(kb, t):
    return _mix64(kb ^ _mix64(uint64(t + 1) * _KT))


@cuda.jit(device=True, inline=True)
def _part_base(tb, i):
    return _mix64(tb + uint64(i + 1) * _KP)


@cuda.jit(device=True, inline=True)
def _unif24(b, k):
    """[0, 1) の fp32 一様乱数（ハッシュの上位 24 bit。rng.uniform の上位 24 bit と同じ）。"""
    return float32(_mix64(b + uint64(k + 1) * _GOLD) >> uint64(40)) * _EPS24


@cuda.jit(device=True, inline=True)
def _unif53(b, k):
    """[0, 1) の fp64 一様乱数（rng.uniform と同じ値）。"""
    return float64(_mix64(b + uint64(k + 1) * _GOLD) >> uint64(11)) * (1.0 / 9007199254740992.0)


@cuda.jit(device=True, inline=True)
def _normal_at(b, k):
    """基点 b の連番 k の標準正規乱数（組 (2p, 2p+1) の Box–Muller, rng.normal_at と同じ並び）。"""
    p = k // 2
    r = math.sqrt(float32(-2.0) * math.log(float32(1.0) - _unif24(b, 2 * p)))
    a = _TWO_PI32 * _unif24(b, 2 * p + 1)
    if k % 2 == 0:
        return r * math.cos(a)
    return r * math.sin(a)


# =====================================================================
# モデル（GPU 用の 1 観測ステップ分の予報, models.py と同じ式・同じ乱数の連番）
# =====================================================================
def _model_device(model):
    """fstep(x, w, pb, s): x (D,) fp32 をその場で 1 観測ステップ進める。w は作業領域、pb は粒子の基点、s はシステムノイズ。"""
    key, D, oi, kw = model.key, model.dim, model.obs_interval, model.meta.get("kw", {})
    if key in ("l96abs", "l96exp"):
        key = "l96"
    if key == "l63s":
        key = "l63"
    if key == "rw":
        @cuda.jit(device=True, inline=True)
        def fstep(x, w, pb, s):
            x[0] += _normal_at(pb, 0) * s
    elif key == "l63":
        dt, sg, rho, beta = (float32(kw[k]) for k in ("dt", "sigma", "rho", "beta"))

        @cuda.jit(device=True, inline=True)
        def fstep(x, w, pb, s):
            a = x[0]
            b = x[1]
            c = x[2]
            for j in range(oi):
                da = sg * (b - a)
                db = a * (rho - c) - b
                dc = a * b - beta * c
                a = a + dt * da + _normal_at(pb, 3 * j) * s
                b = b + dt * db + _normal_at(pb, 3 * j + 1) * s
                c = c + dt * dc + _normal_at(pb, 3 * j + 2) * s
            x[0] = a
            x[1] = b
            x[2] = c
    elif key == "l96":
        F, dt = float32(kw["F"]), float32(kw["dt"])
        assert D % 2 == 0

        @cuda.jit(device=True, inline=True)
        def fstep(x, w, pb, s):
            for st in range(oi):
                for d in range(D):
                    w[d] = x[d]
                for p in range(D // 2):
                    k = st * D + 2 * p
                    r = math.sqrt(float32(-2.0) * math.log(float32(1.0) - _unif24(pb, k)))
                    a = _TWO_PI32 * _unif24(pb, k + 1)
                    for q in range(2):
                        d = 2 * p + q
                        dp1 = w[d + 1 - D if d + 1 >= D else d + 1]
                        dm1 = w[d - 1 + D if d < 1 else d - 1]
                        dm2 = w[d - 2 + D if d < 2 else d - 2]
                        z = r * math.cos(a) if q == 0 else r * math.sin(a)
                        x[d] = w[d] + dt * ((dp1 - dm2) * dm1 - w[d] + F) + z * s
    elif key == "modrsw":
        fstep = _modrsw_device(model)
    else:
        raise KeyError(f"GPU 版のないモデル: {key}")
    return fstep


def _modrsw_device(model):
    """modRSW（prs/modrsw.py の integrate_iau と同じ手順, fp32）。f_modRSW.step_forward_topog の面の流束を
    1 セルずつ流しながら計算する（作業領域を持たない）: 面 0（= 面 nx）を最初に計算して取っておき、
    セル jj の更新に使う右の面 jj+1 は古いセル jj・jj+1 から（jj+1 はまだ書き換えていない）。
    w[0:2nx] にその時間のモデル誤差 η（h, hu）を置く。時刻の変数は fp64。"""
    from . import modrsw as MR
    NX = int(model.meta["nx"])
    HOUR = float(model.meta["hour"])
    Bc = np.asarray(model.meta["B"], np.float32)
    QS = np.asarray(model.meta["qstd"], np.float32)
    G_, HC_, HR_ = float32(MR.G), float32(MR.HC), float32(MR.HR)
    BETA_, ALPHA2_, CC2_, CFL_ = float32(MR.BETA), float32(MR.ALPHA2), float32(MR.CC2), MR.CFL
    MAXS = int(MR.MAX_SUB)            # 小ステップ数の上限（超えたら NaN, modrsw.integrate_iau と同じ）
    DX = float32(1.0 / NX)
    HALF = float32(0.5)
    ZERO = float32(0.0)
    ONE = float32(1.0)

    @cuda.jit(device=True, inline=True)
    def hv(v):
        return ONE if v > ZERO else ZERO

    @cuda.jit(device=True, inline=True)
    def recon(x, l, r):
        """面（左セル l, 右セル r）の再構成: (hm, hum, hrm, hp, hup, hrp, BL, BR)。"""
        Bl = Bc[l]
        Br = Bc[r]
        Bs = max(Bl, Br)
        hl = x[l]
        hr_ = x[r]
        hmi = max(hl + Bl - Bs, ZERO)
        hpl = max(hr_ + Br - Bs, ZERO)
        um = x[NX + l] / hl if hl != ZERO else ZERO
        up = x[NX + r] / hr_ if hr_ != ZERO else ZERO
        rm = x[2 * NX + l] / hl if hl != ZERO else ZERO
        rp = x[2 * NX + r] / hr_ if hr_ != ZERO else ZERO
        return hmi, hmi * um, hmi * rm, hpl, hpl * up, hpl * rp, Bl, Br

    @cuda.jit(device=True, inline=True)
    def flux(hL, huL, hrL, hR, huR, hrR, BL, BR):
        if hL < float32(1e-9):
            uL = ZERO
            rL = ZERO
        else:
            uL = huL / hL
            rL = hrL / hL
        if hR < float32(1e-9):
            uR = ZERO
            rR = ZERO
        else:
            uR = huR / hR
            rR = hrR / hR
        zL = hL + BL
        zR = hR + BR
        hu_ = hv(uL - uR)
        cL = math.sqrt(CC2_ * BETA_ * hu_ * hv(zL - HR_) + G_ * hL * hv(HC_ - zL))
        cR = math.sqrt(CC2_ * BETA_ * hu_ * hv(zR - HR_) + G_ * hR * hv(HC_ - zR))
        SL = min(uL - cL, uR - cR)
        SR = max(uL + cL, uR + cR)
        a = zR - zL
        bb = zL - HR_
        if a == ZERO:
            Ib = BETA_ * hu_ * hv(bb)
            Itb = HALF * BETA_ * hu_ * hv(bb)
        else:
            d = (a + bb) / a
            ee = (a * a - bb * bb) / (a * a)
            Ib = BETA_ * hu_ * (d * hv(a + bb) - (bb / a) * hv(bb))
            Itb = HALF * BETA_ * hu_ * (ee * hv(a + bb) + (bb * bb / (a * a)) * hv(bb))
        V2 = -CC2_ * (rL - rR) * HALF * (hL + hR)
        V3 = -hu_ * (uL - uR) * (hR * Ib - (hL - hR) * Itb)
        if SL > ZERO:
            Ph = HALF * G_ * (hL * hL + ((HC_ - BL) * (HC_ - BL) - hL * hL) * hv(zL - HC_))
            F1 = hL * uL
            F2 = hL * uL * uL + Ph - HALF * V2
            F3 = hL * uL * rL - HALF * V3
        elif SR < ZERO:
            Ph = HALF * G_ * (hR * hR + ((HC_ - BR) * (HC_ - BR) - hR * hR) * hv(zR - HC_))
            F1 = hR * uR
            F2 = hR * uR * uR + Ph + HALF * V2
            F3 = hR * uR * rR + HALF * V3
        elif SL < ZERO and SR > ZERO:
            PhL = HALF * G_ * (hL * hL + ((HC_ - BL) * (HC_ - BL) - hL * hL) * hv(zL - HC_))
            PhR = HALF * G_ * (hR * hR + ((HC_ - BR) * (HC_ - BR) - hR * hR) * hv(zR - HC_))
            den = SR - SL
            k = HALF * (SL + SR) / den
            F1 = (hL * uL * SR - hR * uR * SL + SL * SR * (hR - hL)) / den
            F2 = ((hL * uL * uL + PhL) * SR - (hR * uR * uR + PhR) * SL + SL * SR * (huR - huL)) / den - k * V2
            F3 = (hL * uL * rL * SR - hR * uR * rR * SL + SL * SR * (hrR - hrL)) / den - k * V3
        else:
            F1 = ZERO
            F2 = ZERO
            F3 = ZERO
        # (Pp, Pm) = (F + V/2, F − V/2), V1 = 0
        return F1, F2 + HALF * V2, F3 + HALF * V3, F1, F2 - HALF * V2, F3 - HALF * V3

    @cuda.jit(device=True, inline=True)
    def sb_term(a1, a2, Bm, Bp):
        zm = a1 + Bm
        zp = a2 + Bp
        if zm <= HC_ and zp <= HC_:
            return HALF * G_ * (a1 * a1 - a2 * a2)
        elif zm <= HC_ and zp > HC_:
            return HALF * G_ * (a1 * a1 - (HC_ - Bp) * (HC_ - Bp))
        elif zm > HC_ and zp <= HC_:
            return HALF * G_ * ((HC_ - Bm) * (HC_ - Bm) - a2 * a2)
        return HALF * G_ * ((HC_ - Bm) * (HC_ - Bm) - (HC_ - Bp) * (HC_ - Bp))

    @cuda.jit(device=True, inline=True)
    def time_step(x):
        m = ZERO
        for j in range(NX):
            jr = j + 1 if j + 1 < NX else 0
            h = x[j]
            u = x[NX + j] / h
            ur = x[NX + jr] / x[jr]
            c = math.sqrt(CC2_ * BETA_ * hv(u - ur) * hv(h + Bc[j] - HR_) + G_ * h * hv(-h - Bc[j] + HC_))
            a = max(abs(u - c), abs(u + c))
            if a > m:
                m = a
        return CFL_ * (1.0 / NX) / float64(m)

    @cuda.jit(device=True, inline=True)
    def fstep(x, w, pb, s):
        for j in range(NX):
            w[j] = s * QS[j] * _normal_at(pb, j)
            w[NX + j] = s * QS[NX + j] * _normal_at(pb, NX + j)
        tn = 0.0
        ns = 0
        while tn < HOUR:
            dt = time_step(x)
            ns += 1
            if not (dt > 0.0) or dt != dt or ns > MAXS:
                for j in range(NX):
                    x[j] = float32(math.nan)
                return
            tn = tn + dt
            if tn > HOUR:
                dt = dt - (tn - HOUR) + 1e-12
                tn = HOUR + 1e-12
            dt32 = float32(dt)
            for j in range(NX):
                if x[j] < float32(1e-9):
                    x[j] = ZERO
                    x[NX + j] = ZERO
                if x[2 * NX + j] < ZERO:
                    x[2 * NX + j] = ZERO
            # 面 0（左 nx-1, 右 0）
            m0, mu0, mr0, p0, pu0, pr0, BL0, BR0 = recon(x, NX - 1, 0)
            Q1, Q2, Q3, Q4, Q5, Q6 = flux(m0, mu0, mr0, p0, pu0, pr0, BL0, BR0)
            Z1, Z2, Z3, Z4, Z5, Z6 = Q1, Q2, Q3, Q4, Q5, Q6        # 面 nx 用に保存
            zm0 = m0
            # 左の面の値（Pm と右側の再構成 hp）
            Lm1, Lm2, Lm3 = Q4, Q5, Q6
            Lhp = p0
            for jj in range(NX):
                if jj == NX - 1:
                    R1, R2, R3 = Z1, Z2, Z3
                    N4, N5, N6 = Z4, Z5, Z6
                    a1 = zm0
                    nhp = p0
                else:
                    m1, mu1, mr1, p1, pu1, pr1, BL1, BR1 = recon(x, jj, jj + 1)
                    R1, R2, R3, N4, N5, N6 = flux(m1, mu1, mr1, p1, pu1, pr1, BL1, BR1)
                    a1 = m1
                    nhp = p1
                sb = sb_term(a1, Lhp, Bc[jj], Bc[jj])
                hr_old = x[2 * NX + jj]
                x[jj] = x[jj] - dt32 * (R1 - Lm1) / DX
                x[NX + jj] = x[NX + jj] - dt32 * (R2 - Lm2) / DX + dt32 * sb / DX
                x[2 * NX + jj] = hr_old - dt32 * (R3 - Lm3) / DX - dt32 * ALPHA2_ * hr_old
                Lm1, Lm2, Lm3 = N4, N5, N6
                Lhp = nhp
            f = float32(dt / HOUR)
            for j in range(NX):
                x[j] += f * w[j]
                x[NX + j] += f * w[NX + j]

    return fstep


_MODEL_KERNELS = {}


def _model_kernels(model):
    """モデルごとのカーネル（初期化・予報＋対数尤度・ブートストラップの仕上げ）。モデルの設定ごとに 1 回コンパイル。"""
    sig = (model.key, model.dim, model.obs_interval, tuple(sorted(model.meta.get("kw", {}).items())),
           model.meta.get("obs_stride", 1))
    if sig in _MODEL_KERNELS:
        return _MODEL_KERNELS[sig]
    D = model.dim
    stride = int(model.meta.get("obs_stride", 1))
    NOBS = (D + stride - 1) // stride
    ABS = model.meta.get("obs_op", "id") == "abs"
    EXP = model.meta.get("obs_op", "id") == "exp"
    fstep = _model_device(model)
    G = max(1, TPB // D)              # 重み付き平均のグループ数
    GS, DS = G, D
    CNST = float32(-0.5 * NOBS)
    L2P = float32(_LOG2PI)

    if model.key == "modrsw":
        NX = int(model.meta["nx"])
        OH = np.asarray(model.meta["obs_h"], np.int64)
        OU = np.asarray(model.meta["obs_ur"], np.int64)
        sh, su, sr = (float(v) for v in model.meta["obs_sigma"])
        IH, IU, IR = float32(1.0 / sh ** 2), float32(1.0 / su ** 2), float32(1.0 / sr ** 2)
        NOB = len(OH) + 2 * len(OU)
        LC = float32(-0.5 * (len(OH) * math.log(2 * math.pi * sh * sh) + len(OU) * math.log(2 * math.pi * su * su)
                             + len(OU) * math.log(2 * math.pi * sr * sr)))
        NOBf = float32(NOB)

        @cuda.jit(device=True, inline=True)
        def llfun(x, obs, t, so):
            """models.modrsw の loglik と同じ（so = 観測誤差の倍率 κ）。"""
            a = float32(0.0)
            for q in range(OH.shape[0]):
                j = OH[q]
                e = x[j] - obs[t, j]
                a += e * e * IH
            for q in range(OU.shape[0]):
                j = OU[q]
                hj = x[j]
                if not (hj > float32(0.0)):
                    return float32(-math.inf)
                e = x[NX + j] / hj - obs[t, NX + j]
                a += e * e * IU
                e = x[2 * NX + j] / hj - obs[t, 2 * NX + j]
                a += e * e * IR
            return float32(-0.5) * a / (so * so) + LC - NOBf * math.log(so)
    else:
        @cuda.jit(device=True, inline=True)
        def llfun(x, obs, t, so):
            v = so * so
            d2 = float32(0.0)
            for d in range(0, D, stride):
                e = (abs(x[d]) if ABS else (math.exp(x[d] / float32(6.0)) if EXP else x[d])) - obs[t, d]
                d2 += e * e
            return float32(-0.5) * d2 / v + CNST * (L2P + math.log(v))

    @cuda.jit
    def init(X, kb, mean0, std):
        b = cuda.blockIdx.x
        n = X.shape[2]
        tb = _time_base(kb[b], -1)
        for i in range(cuda.threadIdx.x, n, TPB):
            pb = _part_base(tb, i)
            for d in range(D):
                X[b, d, i] = mean0[d] + std[d] * _normal_at(pb, d)

    @cuda.jit(fastmath=True)
    def forecast(X, P, obs, t, kbf, LL, KEY):
        g = cuda.grid(1)
        B = X.shape[0]
        n = X.shape[2]
        if g >= B * n:
            return
        b = g // n
        i = g - b * n
        s = float32(P[b, 0])
        so = float32(P[b, 1])
        v = so * so
        x = cuda.local.array(D, float32)
        w = cuda.local.array(D, float32)
        pb = _part_base(_time_base(kbf[b], t), i)
        for d in range(D):
            x[d] = X[b, d, i]
        fstep(x, w, pb, s)
        ll = llfun(x, obs, t, so)
        LL[b, i] = ll if ll == ll else float32(-math.inf)        # 発散した粒子（NaN）は重み 0
        for d in range(D):
            X[b, d, i] = x[d]
        KEY[b, i] = x[0]

    @cuda.jit
    def finish(X, X2, LL, IDX, C, t, kbr, tsc, ttail, SC, TL, truth, do_est, SQ, resample):
        """1 候補 1 ブロック。LL (B, n) は対数尤度（w に書き換える）。SC・TL・SQ (B,) fp64 に加算。
        resample=0 なら logmeanexp だけ（LPF の予測スコア）。"""
        b = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        n = X.shape[2]
        sh = cuda.shared.array(TPB, float64)
        shf = cuda.shared.array(TPB, float32)
        sest = cuda.shared.array((GS, DS), float32)
        lmax = float32(-3.0e38)
        for i in range(tid, n, TPB):
            if LL[b, i] > lmax:
                lmax = LL[b, i]
        shf[tid] = lmax
        cuda.syncthreads()
        h = TPB // 2
        while h > 0:
            if tid < h and shf[tid + h] > shf[tid]:
                shf[tid] = shf[tid + h]
            cuda.syncthreads()
            h //= 2
        m = shf[0]
        cuda.syncthreads()
        acc = 0.0
        for i in range(tid, n, TPB):
            wi = math.exp(LL[b, i] - m)
            LL[b, i] = wi
            acc += wi
        sh[tid] = acc
        cuda.syncthreads()
        h = TPB // 2
        while h > 0:
            if tid < h:
                sh[tid] += sh[tid + h]
            cuda.syncthreads()
            h //= 2
        S = sh[0]
        if tid == 0:
            inc = float64(m) + math.log(S / n) if m > float32(-1.0e37) else -math.inf
            if t >= tsc:
                SC[b] += inc
            if t >= ttail:
                TL[b] += inc
        if resample == 0:
            return
        # ---- 重み付き平均（RMSE 用）
        if do_est:
            for q in range(tid, G * D, TPB):          # D > TPB（modRSW の 600）でも全成分を埋める
                g = q // D
                d = q - g * D
                a = float32(0.0)
                for i in range(g, n, G):
                    a += LL[b, i] * X[b, d, i]
                sest[g, d] = a
            cuda.syncthreads()
            if tid == 0:
                e2 = 0.0
                for dd in range(D):
                    a = float32(0.0)
                    for gg in range(G):
                        a += sest[gg, dd]
                    e = float64(a) / S - truth[t, dd]
                    e2 += e * e
                SQ[b] += e2 / D
        cuda.syncthreads()
        # ---- 累積和（第 1 成分の順, 各スレッドが連続する塊 → 塊の和を走査）
        chunk = (n + TPB - 1) // TPB
        lo = tid * chunk
        hi = min(n, lo + chunk)
        a = float32(0.0)
        for i in range(lo, hi):
            a += LL[b, IDX[b, i]]
        shf[tid] = a
        cuda.syncthreads()
        if tid == 0:
            c = float32(0.0)
            for q in range(TPB):
                tmp = shf[q]
                shf[q] = c
                c += tmp
        cuda.syncthreads()
        a = shf[tid]
        for i in range(lo, hi):
            a += LL[b, IDX[b, i]]
            C[b, i] = a
        cuda.syncthreads()
        # ---- systematic
        U = _unif53(_time_base(kbr[b], t), 0)
        tot = C[b, n - 1]
        for j in range(tid, n, TPB):
            u = float32((j + U) / n) * tot
            lo2 = 0
            hi2 = n - 1
            while lo2 < hi2:
                mid = (lo2 + hi2) // 2
                if C[b, mid] < u:
                    lo2 = mid + 1
                else:
                    hi2 = mid
            src = IDX[b, lo2]
            for d in range(D):
                X2[b, d, j] = X[b, d, src]

    k = dict(init=init, forecast=forecast, finish=finish)
    _MODEL_KERNELS[sig] = k
    return k


# =====================================================================
# 状態（1 回の evaluate / successive_halving の間 GPU 上に置くもの）
# =====================================================================
class _Data:
    """問題ごとに 1 回だけ GPU に送るもの（観測・真値）。"""
    def __init__(self, prob):
        self.obs = cuda.to_device(np.ascontiguousarray(prob.obs, dtype=np.float32))
        tr = prob.truth if prob.truth is not None else np.zeros((1, prob.model.dim))
        self.truth = cuda.to_device(np.ascontiguousarray(tr, dtype=np.float64))
        self.has_truth = prob.truth is not None


def _data(prob):
    d = getattr(prob, "_gpu_data", None)
    if d is None or d.obs.shape[0] != len(prob.obs):
        d = _Data(prob)
        prob._gpu_data = d
    return d


class _State:
    def __init__(self, prob, P, kbi, kbf, kbr, n):
        self.prob = prob
        self.data = _data(prob)
        self.B, self.n = len(P), int(n)
        k = prob.filter.kern
        self.X = cuda.device_array((self.B, prob.model.dim, self.n), np.float32)
        k["init"][self.B, TPB](self.X, cuda.to_device(kbi),
                               cuda.to_device(prob.mean0.astype(np.float32)),
                               cuda.to_device(np.broadcast_to(np.asarray(prob.model.init_std, np.float32), (prob.model.dim,)).copy()))
        self.set_cands(P, kbf, kbr)
        self._alloc()

    def set_cands(self, P, kbf, kbr):
        self.P = cuda.to_device(np.ascontiguousarray(P, dtype=np.float64))
        self.kbf = cuda.to_device(np.ascontiguousarray(kbf))
        self.kbr = cuda.to_device(np.ascontiguousarray(kbr))
        self.B = len(P)

    def _alloc(self):
        B, n, D = self.B, self.n, self.prob.model.dim
        self.X2 = cuda.device_array((B, D, n), np.float32)
        self.LL = cuda.device_array((B, n), np.float32)
        self.KEY = cp.empty((B, n), np.float32)
        self.KEYn = cuda.as_cuda_array(self.KEY)
        self.C = cuda.device_array((B, n), np.float32)
        self.SC = cuda.to_device(np.zeros(B))
        self.TL = cuda.to_device(np.zeros(B))
        self.SQ = cuda.to_device(np.zeros(B))
        self.prob.filter.alloc(self)

    def zero_scores(self):
        z = np.zeros(self.B)
        self.SC.copy_to_device(z)
        self.TL.copy_to_device(z)
        self.SQ.copy_to_device(z)

    def select(self, order, n_new, P, kbf, kbr):
        """候補を order に絞り、粒子を n_new 個にタイル複製（CPU 版の X[order][:, tile, :]）。"""
        Xc = cp.asarray(self.X)
        tile = cp.arange(n_new, dtype=cp.int64) % self.n
        Xn = cp.ascontiguousarray(Xc[cp.asarray(np.asarray(order, np.int64))][:, :, tile])
        self._Xcp = Xn                     # cupy の配列を保持（numba の配列はその view）
        self.X = cuda.as_cuda_array(Xn)
        self.n = int(n_new)
        self.set_cands(P, kbf, kbr)
        self._alloc()

    def run(self, t0, t1, tsc, ttail):
        f = self.prob.filter
        burn = self.prob.model.burn_in
        for t in range(t0, t1):
            f.gstep(self, t, tsc, ttail, int(self.data.has_truth and t >= burn))


# =====================================================================
# フィルタ（GPU 版）
# =====================================================================
class GpuBootstrapPF:
    name = "bootstrap"
    gpu = True

    def __init__(self, model, parallel=None):
        self.model = model
        self.param_names = tuple(model.param_names)
        self.kern = _model_kernels(model)

    def alloc(self, st):
        pass

    def gstep(self, st, t, tsc, ttail, do_est):
        k = self.kern
        nb = (st.B * st.n + TPB_F - 1) // TPB_F
        k["forecast"][nb, TPB_F](st.X, st.P, st.data.obs, t, st.kbf, st.LL, st.KEYn)
        IDX = cuda.as_cuda_array(cp.argsort(st.KEY, axis=1))
        k["finish"][st.B, TPB](st.X, st.X2, st.LL, IDX, st.C, t, st.kbr, tsc, ttail, st.SC, st.TL,
                               st.data.truth, do_est, st.SQ, 1)
        st.X, st.X2 = st.X2, st.X


@cuda.jit(device=True, inline=True)
def _opred(kind, a0, a1, a2):
    """filters._opred と同じ（観測の予測値）。"""
    if a0 != a0:
        return float32(1.0e3)
    if kind == 0:
        return a0
    if kind == 3:
        return abs(a0)
    if kind == 4:
        return math.exp(a0 / float32(6.0))
    if a0 <= float32(0.0):
        return float32(0.0)
    return (a1 if kind == 1 else a2) / a0


def _lpf_kernels(D, n_loc, Lb, nob, max_temp, ncell=None, nvar=1, log_alpha=False):
    LOGA = bool(log_alpha)
    MT = max_temp
    NC = D if ncell is None else int(ncell)
    NV = int(nvar)
    Lc = Lb // NV
    G = max(1, TPB // D)
    GS, DS = G, D

    NW = TPB // 32

    @cuda.jit(device=True)
    def _bmax(red, v, tid):
        """ブロック内の最大値（warp shuffle → warp ごとの値を共有メモリで）。red は NW+1 以上。"""
        off = 16
        while off > 0:
            o = cuda.shfl_down_sync(0xFFFFFFFF, v, off)
            if o > v:
                v = o
            off //= 2
        if (tid & 31) == 0:
            red[tid >> 5] = v
        cuda.syncthreads()
        if tid == 0:
            a = red[0]
            for q in range(1, NW):
                if red[q] > a:
                    a = red[q]
            red[NW] = a
        cuda.syncthreads()
        return red[NW]

    @cuda.jit(device=True)
    def _ess(LW, b, j, n, m, phi, r1, r2, tid):
        """ESS（重み exp(phi (L − m)), fp32）。r1・r2 は NW+1 以上の共有メモリ。"""
        ph = float32(phi)
        s1 = float32(0.0)
        s2 = float32(0.0)
        for i in range(tid, n, TPB):
            w = math.exp(ph * (LW[b, j, i] - m))
            s1 += w
            s2 += w * w
        off = 16
        while off > 0:
            s1 += cuda.shfl_down_sync(0xFFFFFFFF, s1, off)
            s2 += cuda.shfl_down_sync(0xFFFFFFFF, s2, off)
            off //= 2
        if (tid & 31) == 0:
            r1[tid >> 5] = s1
            r2[tid >> 5] = s2
        cuda.syncthreads()
        if tid == 0:
            a = float32(0.0)
            c = float32(0.0)
            for q in range(NW):
                a += r1[q]
                c += r2[q]
            r1[NW] = a * a / c
        cuda.syncthreads()
        return r1[NW]

    @cuda.jit
    def analysis(X, P, obs, t, kbr, bidx, dist, inpos, ocell, okind, oy, osig, jsc, ness, XL, XN, OUT, ON, LW, SRC, NT):
        q = cuda.blockIdx.x
        b = q // n_loc
        j = q - b * n_loc
        tid = cuda.threadIdx.x
        n = X.shape[2]
        red = cuda.shared.array(TPB, float32)
        r1 = cuda.shared.array(TPB, float32)
        r2 = cuda.shared.array(TPB, float32)
        keys = cuda.shared.array(LPF_PW, float32)
        idx = cuda.shared.array(LPF_PW, int32)
        cum = cuda.shared.array(LPF_PW, float32)
        sd = float32(P[b, 1])
        jit = float32(P[b, 2])
        alpha = float32(10.0 ** P[b, 3]) if LOGA else float32(P[b, 3])
        nes = P[b, 4] * ness                       # 目標の ESS = ess_frac（候補ごと）× n（ness = n）
        iv = float32(1.0) / (sd * sd)
        Pw = 1
        while Pw < n:
            Pw *= 2
        for i in range(tid, n, TPB):
            for k in range(Lb):
                XL[b, j, k, i] = X[b, bidx[j, k], i]
            o = float32(0.0)
            for s in range(nob):
                if inpos[j, s] < 0:
                    rho = math.exp(-alpha * dist[j, s])
                    g = ocell[s]
                    a1 = X[b, NC + g, i] if NV > 1 else float32(0.0)
                    a2 = X[b, 2 * NC + g, i] if NV > 2 else float32(0.0)
                    d = _opred(okind[s], X[b, g, i], a1, a2) - obs[t, oy[s]]
                    o -= float32(0.5) * rho * d * d * (iv / (osig[s] * osig[s]))
            OUT[b, j, i] = o
        cuda.syncthreads()
        r = 1.0
        it = 0
        tb = _time_base(kbr[b], t)
        tj = _time_base(kbr[b] ^ _KJIT, t)
        k0 = (Lc - 1) // 2
        while True:
            lmax = float32(-3.0e38)
            for i in range(tid, n, TPB):
                v = OUT[b, j, i]
                for s in range(nob):
                    k = inpos[j, s]
                    if k >= 0:
                        a1 = XL[b, j, Lc + k, i] if NV > 1 else float32(0.0)
                        a2 = XL[b, j, 2 * Lc + k, i] if NV > 2 else float32(0.0)
                        d = _opred(okind[s], XL[b, j, k, i], a1, a2) - obs[t, oy[s]]
                        v -= float32(0.5) * d * d * (iv / (osig[s] * osig[s]))
                if v != v:                         # 念のため: NaN の重みは 0 に
                    v = float32(-3.0e38)
                LW[b, j, i] = v
                if v > lmax:
                    lmax = v
            cuda.syncthreads()
            m = _bmax(red, lmax, tid)
            if it >= MT - 1 or _ess(LW, b, j, n, m, r, r1, r2, tid) >= nes:
                phi = r
            else:
                a = 0.0
                c = r
                for _ in range(40):
                    mdl = 0.5 * (a + c)
                    if _ess(LW, b, j, n, m, mdl, r1, r2, tid) >= nes:
                        a = mdl
                    else:
                        c = mdl
                phi = max(a, 1e-12)
            # 重み・並べ替えの鍵（ブロックの中心部の点）
            for i in range(tid, Pw, TPB):
                if i < n:
                    LW[b, j, i] = float32(math.exp(phi * float64(LW[b, j, i] - m)))
                    kv = XL[b, j, k0, i]
                    # 壊れた粒子（NaN）の鍵は詰め物（3e38）より小さい有限値に。NaN のままだと比較がすべて偽になって
                    # bitonic の並べ替えが壊れ、詰め物の番号（≥ n）が前に来て LW を範囲外まで読む（他の候補のメモリ）
                    keys[i] = kv if kv == kv else float32(1.0e38)
                else:
                    keys[i] = float32(3.0e38)
                idx[i] = i
            cuda.syncthreads()
            kk = 2
            while kk <= Pw:
                jj = kk // 2
                while jj > 0:
                    for i in range(tid, Pw, TPB):
                        l = i ^ jj
                        if l > i:
                            up = (i & kk) == 0
                            ki = keys[i]
                            kl = keys[l]
                            if (ki > kl) == up:
                                keys[i] = kl
                                keys[l] = ki
                                ii = idx[i]
                                idx[i] = idx[l]
                                idx[l] = ii
                    cuda.syncthreads()
                    jj //= 2
                kk *= 2
            # 累積和（並べた順）
            chunk = (n + TPB - 1) // TPB
            lo = tid * chunk
            hi = min(n, lo + chunk)
            a32 = float32(0.0)
            for i in range(lo, hi):
                a32 += LW[b, j, idx[i]]
            red[tid] = a32
            cuda.syncthreads()
            if tid == 0:
                c32 = float32(0.0)
                for qq in range(TPB):
                    tmp = red[qq]
                    red[qq] = c32
                    c32 += tmp
            cuda.syncthreads()
            a32 = red[tid]
            for i in range(lo, hi):
                a32 += LW[b, j, idx[i]]
                cum[i] = a32
            cuda.syncthreads()
            U = _unif53(_part_base(tb, 1000003 + j), it)
            tot = cum[n - 1]
            for jj in range(tid, n, TPB):
                u = float32((jj + U) / n) * tot
                lo2 = 0
                hi2 = n - 1
                while lo2 < hi2:
                    mid = (lo2 + hi2) // 2
                    if cum[mid] < u:
                        lo2 = mid + 1
                    else:
                        hi2 = mid
                SRC[b, j, jj] = idx[lo2]
            cuda.syncthreads()
            for jj in range(tid, n, TPB):
                sr = SRC[b, j, jj]
                child = jj > 0 and SRC[b, j, jj - 1] == sr
                ON[b, j, jj] = OUT[b, j, sr]
                if child and jit > float32(0.0):
                    base = _part_base(tj, (j * MT + it) * n + jj)
                    for k in range(Lb):
                        XN[b, j, k, jj] = XL[b, j, k, sr] + jit * jsc[bidx[j, k]] * _normal_at(base, k)
                else:
                    for k in range(Lb):
                        XN[b, j, k, jj] = XL[b, j, k, sr]
            cuda.syncthreads()
            for i in range(tid, n, TPB):
                OUT[b, j, i] = ON[b, j, i]
                for k in range(Lb):
                    XL[b, j, k, i] = XN[b, j, k, i]
            cuda.syncthreads()
            it += 1
            r -= phi
            if r <= 1e-12:
                break
        if tid == 0:
            NT[b, j] = it

    @cuda.jit
    def merge(X, XL, mj, mpos, mw, t, truth, do_est, SQ):
        b = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        n = X.shape[2]
        sest = cuda.shared.array((GS, DS), float32)
        for i in range(tid, n, TPB):
            for d in range(D):
                X[b, d, i] = (float32(mw[d, 0]) * XL[b, mj[d, 0], mpos[d, 0], i]
                              + float32(mw[d, 1]) * XL[b, mj[d, 1], mpos[d, 1], i])
        cuda.syncthreads()
        if do_est:
            for q in range(tid, G * D, TPB):          # D > TPB でも全成分
                g = q // D
                d = q - g * D
                a = float32(0.0)
                for i in range(g, n, G):
                    a += X[b, d, i]
                sest[g, d] = a
            cuda.syncthreads()
            if tid == 0:
                e2 = 0.0
                for dd in range(D):
                    a = float32(0.0)
                    for gg in range(G):
                        a += sest[gg, dd]
                    e = float64(a) / n - truth[t, dd]
                    e2 += e * e
                SQ[b] += e2 / D

    return analysis, merge


class GpuLocalPF:
    """filters.LocalPF の GPU 版（同じ手順・同じ乱数の連番）。1 候補の粒子数は LPF_PW 以下。"""
    name = "lpf"
    gpu = True

    def __init__(self, model, n_loc=4, overlap=2, ess_frac=0.8, max_temp=30, jit=0.1, alpha=0.5, parallel=None,
                 sys=None, obs=None, log_alpha=False):
        from .filters import _lpf_blocks, _lpf_spec
        self.log_alpha = bool(log_alpha)
        self.model = model
        self.n_loc, self.ess_frac, self.max_temp = int(n_loc), float(ess_frac), int(max_temp)
        sp = _lpf_spec(model)
        ocell = np.asarray(sp["ocell"], dtype=np.int64)
        bidx, dist, inpos, mj, mpos, mw = _lpf_blocks(sp["ncell"], ocell, self.n_loc, int(overlap), sp["nvar"])
        self.Lb = bidx.shape[1]
        self.dev = dict(bidx=cuda.to_device(bidx), dist=cuda.to_device(dist.astype(np.float32)),
                        inpos=cuda.to_device(inpos), ocell=cuda.to_device(ocell),
                        okind=cuda.to_device(np.asarray(sp["okind"], np.int64)),
                        oy=cuda.to_device(np.asarray(sp["oy"], np.int64)),
                        osig=cuda.to_device(np.asarray(sp["osig"], np.float32)),
                        jsc=cuda.to_device(np.asarray(sp["jsc"], np.float32)),
                        mj=cuda.to_device(mj), mpos=cuda.to_device(mpos), mw=cuda.to_device(mw))
        self.kern = _model_kernels(model)
        self._ana, self._merge = _lpf_kernels(model.dim, self.n_loc, self.Lb, len(ocell), self.max_temp,
                                              int(sp["ncell"]), int(sp["nvar"]), self.log_alpha)
        # log_alpha=True: 探索するのは log10 α（パラメータ名 "log_alpha", カーネルは 10^P で使う）
        an = "log_alpha" if self.log_alpha else "alpha"
        self.param_names = tuple(model.param_names) + ("jit", an, "ess_frac")
        self.defaults = {"jit": float(jit), an: float(np.log10(alpha) if self.log_alpha else alpha),
                         "ess_frac": float(ess_frac)}
        for nm_, v_ in (("sys", sys), ("obs", obs)):          # 探索しないときの固定値（modRSW の κ など）
            if v_ is not None:
                self.defaults[nm_] = float(v_)
        self.last_ntemp = None

    def alloc(self, st):
        assert st.n <= LPF_PW, f"GPU 版 LPF の 1 候補の粒子数は {LPF_PW} まで（n={st.n}）"
        B, n, J, Lb = st.B, st.n, self.n_loc, self.Lb
        st.XL = cuda.device_array((B, J, Lb, n), np.float32)
        st.XN = cuda.device_array((B, J, Lb, n), np.float32)
        st.OUT = cuda.device_array((B, J, n), np.float32)
        st.ON = cuda.device_array((B, J, n), np.float32)
        st.LW = cuda.device_array((B, J, n), np.float32)
        st.SRC = cuda.device_array((B, J, n), np.int32)
        st.NT = cuda.device_array((B, J), np.int32)
        st.IDXD = cuda.device_array((1, 1), np.int64)      # finish(resample=0) では使わない（型を合わせるだけ）

    def gstep(self, st, t, tsc, ttail, do_est):
        k, dv = self.kern, self.dev
        nb = (st.B * st.n + TPB_F - 1) // TPB_F
        k["forecast"][nb, TPB_F](st.X, st.P, st.data.obs, t, st.kbf, st.LL, st.KEYn)
        k["finish"][st.B, TPB](st.X, st.X2, st.LL, st.IDXD, st.C, t, st.kbr, tsc, ttail, st.SC, st.TL,
                               st.data.truth, 0, st.SQ, 0)
        self._ana[st.B * self.n_loc, TPB](st.X, st.P, st.data.obs, t, st.kbr, dv["bidx"], dv["dist"], dv["inpos"],
                                          dv["ocell"], dv["okind"], dv["oy"], dv["osig"], dv["jsc"],
                                          float(st.n), st.XL, st.XN, st.OUT,
                                          st.ON, st.LW, st.SRC, st.NT)
        self._merge[st.B, TPB](st.X, st.XL, dv["mj"], dv["mpos"], dv["mw"], t, st.data.truth, do_est, st.SQ)


def _pff_kernels(D, stride, obs_op, n_iter, ds_fac, ds_patience, max_move):
    """filters.PFF の解析（1 候補 1 ブロック, 反復をカーネル内で回す）。"""
    ABS = obs_op == "abs"
    EXP = obs_op == "exp"
    TP = TPB_PFF
    NW = TP // 32
    NW1 = NW + 1
    DD = D * D
    D2 = 2 * D
    FAC = float64(ds_fac)
    MM = float64(max_move)

    @cuda.jit(max_registers=64)
    def analysis(X, P, obs, t, G, FR, GJ, t_truth, do_est, SQ, DSL):
        b = cuda.blockIdx.x
        tid = cuda.threadIdx.x
        n = X.shape[2]
        mean = cuda.shared.array(D, float32)
        Bm = cuda.shared.array((D, D), float32)
        Bi = cuda.shared.array((D, D), float32)
        wd = cuda.shared.array(D, float32)
        iw = cuda.shared.array(D, float32)
        fac = cuda.shared.array(D, float64)
        red = cuda.shared.array(NW1, float64)
        ctl = cuda.shared.array(4, float64)          # ds, prev, cnt, 動かす(1)/止める(0)/打ち切る(-1)
        so = float32(P[b, 1])
        iv = float32(1.0) / (so * so)
        alpha = 10.0 ** P[b, 2]
        rin = P[b, 3]
        # ---- 平均・局所化した共分散
        for d in range(tid, D, TP):
            a = float32(0.0)
            for i in range(n):
                a += X[b, d, i]
            mean[d] = a / n
        cuda.syncthreads()
        for e in range(tid, DD, TP):
            p_ = e // D
            q = e - p_ * D
            if q >= p_:
                a = float32(0.0)
                mp = mean[p_]
                mq = mean[q]
                for i in range(n):
                    a += (X[b, p_, i] - mp) * (X[b, q, i] - mq)
                dd = q - p_
                if D - dd < dd:
                    dd = D - dd
                v = a / (n - 1) * float32(math.exp(-(dd / rin) ** 2))
                Bm[p_, q] = v
                Bm[q, p_] = v
        cuda.syncthreads()
        if tid == 0:
            tr = 0.0
            ok = 1.0
            for d in range(D):
                tr += Bm[d, d]
            if not math.isfinite(tr):
                ok = 0.0
            for d in range(D):
                Bm[d, d] += float32(1e-6 * tr / D)
            ctl[3] = ok
        cuda.syncthreads()
        if ctl[3] == 0.0:                                  # 予報が発散した候補: 解析しない（RMSE は NaN にする）
            if tid == 0:
                DSL[b] = math.nan
                if do_est:
                    SQ[b] = math.nan
            return
        # ---- 逆行列（Gauss–Jordan, fp64, 対称正定値なのでピボットなし）
        for e in range(tid, D * D2, TP):
            r = e // D2
            c = e - r * D2
            GJ[b, r, c] = float64(Bm[r, c]) if c < D else (1.0 if c - D == r else 0.0)
        cuda.syncthreads()
        for k in range(D):
            piv = GJ[b, k, k]
            cuda.syncthreads()
            for c in range(tid, D2, TP):
                GJ[b, k, c] /= piv
            cuda.syncthreads()
            for r in range(tid, D, TP):
                fac[r] = GJ[b, r, k]
            cuda.syncthreads()
            for e in range(tid, D * D2, TP):
                r = e // D2
                c = e - r * D2
                if r != k:
                    GJ[b, r, c] -= fac[r] * GJ[b, k, c]
            cuda.syncthreads()
        for e in range(tid, DD, TP):
            r = e // D
            c = e - r * D
            Bi[r, c] = float32(GJ[b, r, D + c])
        for d in range(tid, D, TP):
            wd[d] = float32(alpha) * Bm[d, d]
            iw[d] = float32(1.0) / wd[d]
        if tid == 0:
            ctl[0] = 10.0 ** P[b, 4]
            ctl[1] = math.inf
            ctl[2] = 0.0
        cuda.syncthreads()
        nD = n * D
        for it in range(n_iter):
            # ∇log p(x_i | y)
            for e in range(tid, nD, TP):
                d = e // n
                i = e - d * n
                g = float32(0.0)
                for q in range(D):
                    g -= Bi[d, q] * (X[b, q, i] - mean[q])
                if d % stride == 0:
                    xv = X[b, d, i]
                    if ABS:
                        g += (float32(1.0) if xv >= float32(0.0) else float32(-1.0)) * (obs[t, d] - abs(xv)) * iv
                    elif EXP:
                        h = math.exp(xv / float32(6.0))
                        g += h / float32(6.0) * (obs[t, d] - h) * iv
                    else:
                        g += (obs[t, d] - xv) * iv
                G[b, d, i] = g
            cuda.syncthreads()
            # (1/n) Σ_i [K_d g_i,d + ∂K/∂x_i,d]
            for e in range(tid, nD, TP):
                d = e // n
                j = e - d * n
                xj = X[b, d, j]
                w = iw[d]
                hw = float32(-0.5) * w
                acc = float32(0.0)
                for i in range(n):
                    df = X[b, d, i] - xj
                    kk = math.exp(hw * df * df)
                    acc += kk * (G[b, d, i] - df * w)
                FR[b, d, j] = acc / n
            cuda.syncthreads()
            # f = B · 上の積分、大きさ
            nrm = 0.0
            for e in range(tid, nD, TP):
                d = e // n
                j = e - d * n
                f = float32(0.0)
                for q in range(D):
                    f += Bm[d, q] * FR[b, q, j]
                G[b, d, j] = f
                nrm += float64(f) * f
            off = 16
            while off > 0:
                nrm += cuda.shfl_down_sync(0xFFFFFFFF, nrm, off)
                off //= 2
            if (tid & 31) == 0:
                red[tid >> 5] = nrm
            cuda.syncthreads()
            if tid == 0:
                s_ = 0.0
                for q in range(NW):
                    s_ += red[q]
                ds = ctl[0]
                if not math.isfinite(s_):
                    ctl[3] = -1.0
                elif ds * math.sqrt(s_ / nD) > MM:
                    ctl[0] = ds / FAC
                    ctl[2] = 0.0
                    ctl[3] = 0.0
                else:
                    if s_ > ctl[1]:
                        ctl[0] = ds / FAC
                        ctl[2] = 0.0
                    else:
                        ctl[2] += 1.0
                        if ctl[2] >= ds_patience:
                            ctl[0] = ds * FAC
                            ctl[2] = 0.0
                    ctl[1] = s_
                    ctl[3] = ctl[0]                         # この反復で使う刻み（更新後の値, CPU 版と同じ順）
            cuda.syncthreads()
            mv = ctl[3]
            if mv < 0.0:
                break
            if mv > 0.0:
                ds32 = float32(mv)
                for e in range(tid, nD, TP):
                    d = e // n
                    j = e - d * n
                    X[b, d, j] += ds32 * G[b, d, j]
            cuda.syncthreads()
        if tid == 0:
            DSL[b] = ctl[0]
        # ---- 推定（等重みの平均）と RMSE
        if do_est:
            for d in range(tid, D, TP):
                a = float32(0.0)
                for i in range(n):
                    a += X[b, d, i]
                mean[d] = a / n
            cuda.syncthreads()
            if tid == 0:
                e2 = 0.0
                for d in range(D):
                    e = float64(mean[d]) - t_truth[t, d]
                    e2 += e * e
                SQ[b] += e2 / D

    return analysis


class GpuPFF:
    """filters.PFF の GPU 版（同じ手順。行列は fp32、逆行列は fp64）。"""
    name = "pff"
    gpu = True

    def __init__(self, model, sys=None, obs=None, log_alpha=-2.0, r_in=4.0, log_ds=float(np.log10(0.05)), n_iter=100,
                 ds_fac=1.4, ds_patience=20, max_move=1.0, cost=None, parallel=None):
        ts, to = model.true_params()
        self.model = model
        self.n_iter = int(n_iter)
        self.param_names = tuple(model.param_names) + ("log_alpha", "r_in", "log_ds")
        self.defaults = dict(sys=ts if sys is None else float(sys), obs=to if obs is None else float(obs),
                             log_alpha=float(log_alpha), r_in=float(r_in), log_ds=float(log_ds))
        self.cost_coef = cost
        self.kern = _model_kernels(model)
        self._ana = _pff_kernels(model.dim, int(model.meta.get("obs_stride", 1)), model.meta.get("obs_op", "id"),
                                 self.n_iter, float(ds_fac), int(ds_patience), float(max_move))
        self.last_ds = None

    def step_cost(self, n):
        c0, c1, c2 = self.cost_coef
        return int(round(c0 + c1 * n + c2 * n * n))

    def alloc(self, st):
        B, n, D = st.B, st.n, self.model.dim
        st.G = cuda.device_array((B, D, n), np.float32)
        st.FR = cuda.device_array((B, D, n), np.float32)
        st.GJ = cuda.device_array((B, D, 2 * D), np.float64)
        st.DSL = cuda.device_array(B, np.float64)
        st.IDXD = cuda.device_array((1, 1), np.int64)

    def gstep(self, st, t, tsc, ttail, do_est):
        k = self.kern
        nb = (st.B * st.n + TPB_F - 1) // TPB_F
        k["forecast"][nb, TPB_F](st.X, st.P, st.data.obs, t, st.kbf, st.LL, st.KEYn)
        k["finish"][st.B, TPB](st.X, st.X2, st.LL, st.IDXD, st.C, t, st.kbr, tsc, ttail, st.SC, st.TL,
                               st.data.truth, 0, st.SQ, 0)
        self._ana[st.B, TPB_PFF](st.X, st.P, st.data.obs, t, st.G, st.FR, st.GJ, st.data.truth, do_est, st.SQ, st.DSL)


GPU_FILTERS = {"bootstrap": GpuBootstrapPF, "lpf": GpuLocalPF, "pff": GpuPFF}


# =====================================================================
# engine.evaluate / successive_halving の GPU 版（引数・返り値は同じ）
# =====================================================================
def evaluate(prob, phi, n, rnd, cand_ids, crn, t1=None, batch=None, checkpoints=None):
    from .engine import keys
    phi = np.atleast_2d(np.asarray(phi, dtype=np.float64))
    B = len(phi)
    t1 = prob.T if t1 is None else int(t1)
    cand_ids = np.asarray(cand_ids)
    batch = B if batch is None else int(batch)
    score = np.zeros(B)
    se = np.zeros(B)
    ck = [] if checkpoints is None else [int(c) for c in checkpoints]
    cum = np.zeros((len(ck), B))
    burn = prob.model.burn_in
    ncnt = max(0, t1 - burn) if prob.truth is not None else 0
    for s in range(0, B, batch):
        sl = slice(s, min(B, s + batch))
        ids = cand_ids[sl]
        st = _State(prob, prob.params(phi[sl]), keys(prob.seed, rnd, R.P_INIT, ids, crn),
                    keys(prob.seed, rnd, R.P_FORECAST, ids, crn), keys(prob.seed, rnd, R.P_RESAMPLE, ids, crn), n)
        bounds = sorted(set([0, t1] + [c for c in ck if 0 < c < t1]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            for j, c in enumerate(ck):
                if c == a:
                    cum[j, sl] = st.SC.copy_to_host()
            st.run(a, b, prob.t_score, _TAIL_NONE)
        sc = st.SC.copy_to_host()
        for j, c in enumerate(ck):
            if c <= 0:
                cum[j, sl] = 0.0
            elif c >= t1:
                cum[j, sl] = sc
        score[sl] = sc
        se[sl] = st.SQ.copy_to_host()
    rmse = np.sqrt(se / ncnt) if ncnt > 0 else np.full(B, np.nan)
    from .engine import run_cost
    out = dict(score=score, rmse=rmse, cost=run_cost(prob, B, n, t1))
    if checkpoints is not None:
        out["cum"] = cum
    return out


def successive_halving(prob, phi, rnd, eta=0.5, n_ck=None, crn=True, prune=True, n0=None, recount=False, tail_t0=None):
    from .engine import keys, segment_bounds, run_cost
    phi = np.atleast_2d(np.asarray(phi, dtype=np.float64))
    M = len(phi)
    N, T = prob.N, prob.T
    if n_ck is None:
        n_ck = int(np.ceil(np.log(M) / np.log(1.0 / eta))) if M > 1 else 0
    segs = segment_bounds(T, n_ck, prob.t_score) if prune else [(0, T)]
    n = max(1, N // M) if n0 is None else int(n0)
    active = np.arange(M)
    P_all = prob.params(phi)
    kbi = keys(prob.seed, rnd, R.P_INIT, active, crn)
    kbf_all = keys(prob.seed, rnd, R.P_FORECAST, active, crn)
    kbr_all = keys(prob.seed, rnd, R.P_RESAMPLE, active, crn)
    st = _State(prob, P_all, kbi, kbf_all, kbr_all, n)
    score = np.zeros(M)
    elim_t = np.full(M, T)
    cost = 0
    sched = []
    seg_inc = np.full((len(segs), M), np.nan)
    tail = np.zeros(M)
    t_tail = _TAIL_NONE if tail_t0 is None else max(int(tail_t0), prob.t_score)
    for si, (t0, t1) in enumerate(segs):
        st.zero_scores()
        st.run(t0, t1, prob.t_score, t_tail)
        inc = st.SC.copy_to_host()
        score[active] += inc
        tail[active] += st.TL.copy_to_host()
        seg_inc[si, active] = inc
        cost += run_cost(prob, len(active), n, t1 - t0)
        sched.append((t0, t1, len(active), n))
        if prune and si < len(segs) - 1 and len(active) > 1:
            B = len(active)
            keep = max(1, int(np.ceil(eta * B)))
            rank = inc if (recount and keep == 1) else score[active]
            order = np.argsort(-rank, kind="stable")[:keep]
            dropped = np.setdiff1d(np.arange(B), order)
            elim_t[active[dropped]] = t1
            n_new = max(n, N // keep)
            active = active[order]
            st.select(order, n_new, P_all[active], kbf_all[active], kbr_all[active])
            n = n_new
    win = active[int(np.argmax(score[active]))]
    return dict(winner=int(win), score=score, elim_t=elim_t, cost=int(cost), schedule=sched,
                survivors=active.copy(), seg_inc=seg_inc, tail=tail)


def device_name():
    nm = cuda.get_current_device().name
    return nm.decode() if isinstance(nm, bytes) else str(nm)
