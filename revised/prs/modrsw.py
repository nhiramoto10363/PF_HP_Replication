# -*- coding: utf-8 -*-
"""
modRSW（Kent, Bokhove & Tobias 2017; 設定は Kent+ GMD 投稿 2022 の Table 2）の numba 版
==========================================================================================
Thomas Kent, modRSW_EnKF/f_modRSW.py (MIT, see LICENSE-modRSW.txt) の step_forward_topog・NCPflux_topog・time_step（BC=1 周期, Neq=3, 非回転）を
1 行ずつ写した（元のコードと 3 時間で最大差 4.7e-15）。無次元: 1 時間 = 0.144。
状態は保存形 (h, hu, hr)、セル中心、地形 B は init_cond_topog_cos。前進 Euler・CFL 0.5 の可変刻み。
モデル誤差（加法インフレーション, GMD 式 10）は 1 時間分の η を小ステップの dt に比例して配る（IAU, GMD 付録 B）。
"""
import math
import numpy as np
from numba import njit

FR = 1.1
G = FR ** -2
HC, HR = 1.02, 1.05
BETA, ALPHA2 = 0.2, 10.0
CC2 = 0.1 * G * HR          # parameters.py: c2 = g*Hr, cc2 = 0.1*c2（GMD Table 2 の c0^2 = 0.085）
CFL = 0.5
MAX_SUB = 2000   # 1 時間あたりの小ステップ数の上限（普段は 130〜260）。超えた粒子は壊れたとみなし NaN に


def topog(nx, L=1.0):
    """init_cond_topog_cos の B（セル中心）。"""
    x = np.linspace(0, L, nx + 1)
    k = 2 * np.pi; xp = 0.1; wn = [2, 4, 6]; A = [0.2, 0.1, 0.2]
    B = sum(A[i] * (1 + np.cos(k * (wn[i] * (x - xp) - 0.5))) for i in range(3)) * 0.5
    idx = np.where(B <= np.min(B) + 1e-10)[0]
    B[:idx[0]] = 0; B[idx[-1]:] = 0
    return 0.5 * (B[:nx] + B[1:])


def init_state(B):
    nx = len(B)
    U = np.zeros((3, nx))
    U[0] = np.maximum(0, 1.0 - B); U[1] = 1.0
    return U


@njit(inline='always')
def _hv(x):
    return 1.0 if x > 0 else 0.0


@njit
def time_step(h, hu, B, dx):
    nx = h.shape[0]
    m = 0.0
    for j in range(nx):
        u = hu[j] / h[j]
        ur = hu[(j + 1) % nx] / h[(j + 1) % nx]
        c = math.sqrt(CC2 * BETA * _hv(u - ur) * _hv(h[j] + B[j] - HR) + G * h[j] * _hv(-h[j] - B[j] + HC))
        a = max(abs(u - c), abs(u + c))
        if a > m:
            m = a
    return CFL * dx / m


@njit(inline='always')
def _flux(hL, huL, hrL, hR, huR, hrR, BL, BR, out):
    """NCPflux_topog。out[0:3] = Pp（= Flux + VNC/2）、out[3:6] = Pm（= Flux − VNC/2）。"""
    if hL < 1e-9:
        uL = 0.0; rL = 0.0
    else:
        uL = huL / hL; rL = hrL / hL
    if hR < 1e-9:
        uR = 0.0; rR = 0.0
    else:
        uR = huR / hR; rR = hrR / hR
    zL = hL + BL; zR = hR + BR
    hu_ = _hv(uL - uR)
    cL = math.sqrt(CC2 * BETA * hu_ * _hv(zL - HR) + G * hL * _hv(HC - zL))
    cR = math.sqrt(CC2 * BETA * hu_ * _hv(zR - HR) + G * hR * _hv(HC - zR))
    SL = min(uL - cL, uR - cR)
    SR = max(uL + cL, uR + cR)
    a = zR - zL; b = zL - HR
    if a == 0:
        Ib = BETA * hu_ * _hv(b); Itb = 0.5 * BETA * hu_ * _hv(b)
    else:
        d = (a + b) / a; ee = (a * a - b * b) / (a * a)
        Ib = BETA * hu_ * (d * _hv(a + b) - (b / a) * _hv(b))
        Itb = 0.5 * BETA * hu_ * (ee * _hv(a + b) + (b * b / (a * a)) * _hv(b))
    V1 = 0.0
    V2 = -CC2 * (rL - rR) * 0.5 * (hL + hR)
    V3 = -hu_ * (uL - uR) * (hR * Ib - (hL - hR) * Itb)
    if SL > 0:
        Ph = 0.5 * G * (hL * hL + ((HC - BL) ** 2 - hL * hL) * _hv(zL - HC))
        F1 = hL * uL; F2 = hL * uL * uL + Ph; F3 = hL * uL * rL
        F1 -= 0.5 * V1; F2 -= 0.5 * V2; F3 -= 0.5 * V3
    elif SR < 0:
        Ph = 0.5 * G * (hR * hR + ((HC - BR) ** 2 - hR * hR) * _hv(zR - HC))
        F1 = hR * uR; F2 = hR * uR * uR + Ph; F3 = hR * uR * rR
        F1 += 0.5 * V1; F2 += 0.5 * V2; F3 += 0.5 * V3
    elif SL < 0 and SR > 0:
        PhL = 0.5 * G * (hL * hL + ((HC - BL) ** 2 - hL * hL) * _hv(zL - HC))
        PhR = 0.5 * G * (hR * hR + ((HC - BR) ** 2 - hR * hR) * _hv(zR - HC))
        FL1 = hL * uL; FL2 = hL * uL * uL + PhL; FL3 = hL * uL * rL
        FR1 = hR * uR; FR2 = hR * uR * uR + PhR; FR3 = hR * uR * rR
        den = SR - SL; k = 0.5 * (SL + SR) / den
        F1 = (FL1 * SR - FR1 * SL + SL * SR * (hR - hL)) / den - k * V1
        F2 = (FL2 * SR - FR2 * SL + SL * SR * (huR - huL)) / den - k * V2
        F3 = (FL3 * SR - FR3 * SL + SL * SR * (hrR - hrL)) / den - k * V3
    else:
        F1 = 0.0; F2 = 0.0; F3 = 0.0
    out[0] = F1 + 0.5 * V1; out[1] = F2 + 0.5 * V2; out[2] = F3 + 0.5 * V3
    out[3] = F1 - 0.5 * V1; out[4] = F2 - 0.5 * V2; out[5] = F3 - 0.5 * V3


@njit
def step(h, hu, hr, B, dt, dx, P, hm, hp, fo):
    """step_forward_topog（BC=1）。h, hu, hr をその場で更新。P (6, nx+1)、hm・hp (nx+1, 3) は作業領域。"""
    nx = h.shape[0]
    for j in range(nx):
        if h[j] < 1e-9:
            h[j] = 0.0
            hu[j] = 0.0
        if hr[j] < 0:
            hr[j] = 0.0
    # 面 j（1..nx）: 左セル j-1、右セル j % nx。面 0 = 面 nx
    for j in range(1, nx + 1):
        l = j - 1; r = j % nx
        Bs = max(B[l], B[r])
        hmi = max(h[l] + B[l] - Bs, 0.0); hpl = max(h[r] + B[r] - Bs, 0.0)
        um = hu[l] / h[l] if h[l] != 0 else 0.0
        up = hu[r] / h[r] if h[r] != 0 else 0.0
        rm = hr[l] / h[l] if h[l] != 0 else 0.0
        rp = hr[r] / h[r] if h[r] != 0 else 0.0
        hm[j, 0] = hmi; hm[j, 1] = hmi * um; hm[j, 2] = hmi * rm
        hp[j, 0] = hpl; hp[j, 1] = hpl * up; hp[j, 2] = hpl * rp
    for q in range(3):
        hm[0, q] = hm[nx, q]; hp[0, q] = hp[nx, q]
    for j in range(nx + 1):
        if j == 0:
            BL = B[nx - 1]; BR = B[0]
        else:
            BL = B[j - 1]; BR = B[j % nx]
        _flux(hm[j, 0], hm[j, 1], hm[j, 2], hp[j, 0], hp[j, 1], hp[j, 2], BL, BR, fo)
        for q in range(6):
            P[q, j] = fo[q]
    for jj in range(nx):
        Bm = B[jj] if jj + 1 <= nx - 1 else B[nx - 1]      # Bminus[jj+1] = B[jj]
        Bp = B[0] if jj == 0 else B[jj % nx]                # Bplus[jj]: [0] = B[0], [j] = B[j % nx]
        zm = hm[jj + 1, 0] + Bm
        zp = hp[jj, 0] + Bp
        a1 = hm[jj + 1, 0]; a2 = hp[jj, 0]
        if zm <= HC and zp <= HC:
            sb = 0.5 * G * (a1 * a1 - a2 * a2)
        elif zm <= HC and zp > HC:
            sb = 0.5 * G * (a1 * a1 - (HC - Bp) ** 2)
        elif zm > HC and zp <= HC:
            sb = 0.5 * G * ((HC - Bm) ** 2 - a2 * a2)
        else:
            sb = 0.5 * G * ((HC - Bm) ** 2 - (HC - Bp) ** 2)
        s2 = -ALPHA2 * hr[jj]
        h0 = h[jj] - dt * (P[0, jj + 1] - P[3, jj]) / dx
        h1 = hu[jj] - dt * (P[1, jj + 1] - P[4, jj]) / dx + dt * sb / dx
        h2 = hr[jj] - dt * (P[2, jj + 1] - P[5, jj]) / dx + dt * s2
        # 書き戻しは全セルの計算後（下のループ）。ここでは P の行 0..2 をもう使わないので一時置き場に
        hm[jj, 0] = h0; hm[jj, 1] = h1; hm[jj, 2] = h2
    for jj in range(nx):
        h[jj] = hm[jj, 0]; hu[jj] = hm[jj, 1]; hr[jj] = hm[jj, 2]


@njit
def integrate(h, hu, hr, B, t0, t1, dx, P, hm, hp, fo):
    """run_modRSW と同じ「tmeasure に着地」させる時間刻み。返り値は小ステップ数。"""
    tn = t0
    ns = 0
    while tn < t1:
        dt = time_step(h, hu, B, dx)
        tn = tn + dt
        if tn > t1:
            dt = dt - (tn - t1) + 1e-12
            tn = t1 + 1e-12
        step(h, hu, hr, B, dt, dx, P, hm, hp, fo)
        ns += 1
    return ns


@njit
def integrate_iau(h, hu, hr, B, t1, dx, eh, ehu, P, hm, hp, fo):
    """時刻 0 から t1 まで（integrate と同じ刻み）。各小ステップの後に η·dt/t1 を h・hu に足す（IAU）。
    小ステップが MAX_SUB 回に達しても t1 に届かなければ状態を NaN にして −1 を返す（雑音で h が負になった粒子の暴走対策）。"""
    nx = h.shape[0]
    tn = 0.0
    ns = 0
    while tn < t1:
        dt = time_step(h, hu, B, dx)
        tn = tn + dt
        if tn > t1:
            dt = dt - (tn - t1) + 1e-12
            tn = t1 + 1e-12
        step(h, hu, hr, B, dt, dx, P, hm, hp, fo)
        f = dt / t1
        for j in range(nx):
            h[j] += f * eh[j]
            hu[j] += f * ehu[j]
        ns += 1
        if ns >= MAX_SUB and tn < t1:
            for j in range(nx):
                h[j] = np.nan; hu[j] = np.nan; hr[j] = np.nan
            return -1
    return ns


def coarsen(U, f):
    """保存形の状態 (3, nx) を f 個ずつ平均して (3, nx/f) に（真値 nx=400 → 予報格子 nx=200）。"""
    k, nx = U.shape
    return U.reshape(k, nx // f, f).mean(axis=2)
