# -*- coding: utf-8 -*-
"""
カーネル内で計算する乱数（counter-based）
========================================
乱数は状態を持たず、キー (seed, round, 用途, 候補, t, 粒子 i, 成分 k) のハッシュから直接計算する。
  - スレッド数・並列の分け方・計算の順序によらず同じ値になる（numba の乱数状態を使わない）。
  - CRN（共通乱数）は「候補ごとのキー」を全候補で同じにするだけで得られる。独立乱数は候補番号をキーに入れる。
  - Python 側で乱数配列を作って渡す必要がない（旧 src/crn.py の ThreadedNormal32 は使わない）。

ハッシュは splitmix64 の出力関数。キー → 64 bit の基点 → 粒子ごとの基点 → 連番 k ごとに 1 回ハッシュ。
正規乱数は Box–Muller で 2 個ずつ作る（一様乱数 2 個 = ハッシュ 2 回で正規乱数 2 個）。

注意（HPC の Intel 版 numba, quantized_PF）: SVML は prange の添字方向にベクトル化された exp/log/cos の
結果をスレッドの担当範囲の端で変える。ここの log/cos は粒子ごとの内側ループ（成分方向）にだけ置き、
prange の添字方向にはベクトル化されない形にしている。本実験は 1 ラン 28 スレッドに固定する。
"""
import numpy as np
from numba import njit

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_K_PART = np.uint64(0xD1B54A32D192ED03)
_K_T = np.uint64(0xA24BAED4963EE407)
_INV53 = 1.0 / 9007199254740992.0     # 2^-53
_TWO_PI = 2.0 * np.pi

# 用途（purpose）の番号。キーに入れて、同じ (seed, round, 候補, t) でも用途ごとに別の乱数にする。
P_INIT = 1        # 初期アンサンブル
P_FORECAST = 2    # 予報のシステムノイズ
P_RESAMPLE = 3    # リサンプリングのオフセット
P_FILTER = 4      # フィルタ固有の乱数（正則化の核、摂動観測など）


@njit(inline='always')
def mix64(z):
    """splitmix64 の出力関数（uint64 → uint64）。"""
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


def key_base(seed, rnd, purpose, cand):
    """Python 側: (seed, round, 用途, 候補) から 64 bit の基点を作る。cand=-1 は「全候補で共有」（CRN）。"""
    z = 0x243F6A8885A308D3
    for v in (seed, rnd, purpose, cand + 1):
        z = _mix_int((z + (int(v) & _MASK) * int(_GOLDEN)) & _MASK)
    return np.uint64(z)


_MASK = 0xFFFFFFFFFFFFFFFF


def _mix_int(z):
    """mix64 の Python 整数版（ビット単位で同じ）。"""
    z = ((z ^ (z >> 30)) * int(_M1)) & _MASK
    z = ((z ^ (z >> 27)) * int(_M2)) & _MASK
    return z ^ (z >> 31)


@njit(inline='always')
def time_base(kb, t):
    """基点 kb と時刻 t から、その時刻の基点を作る。"""
    return mix64(kb ^ mix64(np.uint64(t + 1) * _K_T))


@njit(inline='always')
def part_base(tb, i):
    """時刻の基点 tb と粒子番号 i から、粒子ごとの基点を作る。"""
    return mix64(tb + np.uint64(i + 1) * _K_PART)


@njit(inline='always')
def uniform(b, k):
    """基点 b の k 番目の一様乱数 [0, 1)（53 bit）。"""
    return np.float64(mix64(b + np.uint64(k + 1) * _GOLDEN) >> np.uint64(11)) * _INV53


@njit
def fill_normals(b, out):
    """基点 b から標準正規乱数を out に詰める（連番 0, 1, 2, ... の順。Box–Muller で 2 個ずつ）。"""
    m = out.shape[0]
    npair = (m + 1) // 2
    for p in range(npair):
        u1 = 1.0 - uniform(b, 2 * p)          # (0, 1]
        u2 = uniform(b, 2 * p + 1)
        r = np.sqrt(-2.0 * np.log(u1))
        a = _TWO_PI * u2
        out[2 * p] = r * np.cos(a)
        if 2 * p + 1 < m:
            out[2 * p + 1] = r * np.sin(a)


@njit
def normal_at(b, k):
    """fill_normals(b, ·) の k 番目と同じ値（単発で欲しいとき用）。"""
    p = k // 2
    u1 = 1.0 - uniform(b, 2 * p)
    u2 = uniform(b, 2 * p + 1)
    r = np.sqrt(-2.0 * np.log(u1))
    a = _TWO_PI * u2
    return r * np.cos(a) if k % 2 == 0 else r * np.sin(a)
