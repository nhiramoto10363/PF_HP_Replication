# -*- coding: utf-8 -*-
"""
状態空間モデル（フィルタと探索から独立）
========================================
モデルは次の njit 関数を持つ（フィルタのカーネルがクロージャとして取り込む）:
  forecast(x, z, p, work)   1 観測ステップ分（obs_interval 回の小ステップ）を x (D,) にその場で適用。
                            z は標準正規乱数 (n_noise,)、p はハイパーパラメータのベクトル、work は (D,) の作業領域。
  loglik(x, y, p)           観測 y（全成分を持つベクトル。観測しない成分は使わない）の対数尤度。
p の並びはモデルが決める。旧 src/ と同じ 3 モデルは p = (sys, obs)（システムノイズと観測ノイズの標準偏差）。

旧 src/system_models.py・pf_kernel.py と同じ式（Euler 前進＋小ステップごとの加法ノイズ、L96 は偶数成分の観測）。
データは Data/<name>/ の parquet をそのまま読む。
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
LOG2PI = float(np.log(2.0 * np.pi))


@dataclass
class Model:
    name: str
    key: str
    dim: int
    obs_interval: int
    n_noise: int                 # 1 観測ステップに使う正規乱数の個数
    forecast: object             # njit
    loglik: object               # njit
    param_names: tuple
    data_dir: Path
    burn_in: int = 0
    max_steps: object = None
    init_std: float = 2.0
    parallel: bool = False       # 粒子方向の prange を使うか（軽いモデルは逐次の方が速い, 旧 pf_kernel と同じ判断）
    meta: dict = field(default_factory=dict)

    def load_data(self):
        """(obs (T, D), truth (T, D) or None)。旧 src/PF.load_data と同じ切り出し。
        HPC で parquet を読めない場合に備え、同じ内容の data.npz（cache_npz で作る）があればそちらを使う。"""
        npz = self.data_dir / "data.npz"
        if npz.exists():
            z = np.load(npz)
            obs = z["obs"]
            truth = z["truth"] if "truth" in z.files else None
        else:
            obs, truth = self._read_parquet()
        T = len(obs) if self.max_steps is None else min(self.max_steps, len(obs))
        return obs[:T], (None if truth is None else truth[:T])

    def _read_parquet(self):
        obs = pd.read_parquet(self.data_dir / "observations.parquet")
        obs = obs.drop(columns=[c for c in ("t_index",) if c in obs.columns]).to_numpy(np.float64)
        truth = None
        tp = self.data_dir / "true_states.parquet"
        if tp.exists():
            tr = pd.read_parquet(tp)
            truth = tr.drop(columns=[c for c in ("t_index",) if c in tr.columns]).to_numpy(np.float64)
        return obs, truth

    def cache_npz(self):
        """parquet と同じ内容を data.npz に書く（ローカルで 1 回実行）。"""
        obs, truth = self._read_parquet()
        kw = dict(obs=obs) if truth is None else dict(obs=obs, truth=truth)
        np.savez(self.data_dir / "data.npz", **kw)

    def true_params(self):
        meta = json.loads((self.data_dir / "metadata.json").read_text())
        return float(meta["system_noise_std"]), float(meta["obs_noise_std"])

    def init_mean(self, obs):
        """初期アンサンブルの平均（旧 src/crn._init_center: 第 1 成分だけ観測の平均）。"""
        m = np.zeros(self.dim)
        c0 = float(np.nanmean(obs[:, 0]))
        m[0] = c0 if np.isfinite(c0) else 0.0
        return m


# =====================================================================
# RandomWalk（D=1）
# =====================================================================
def random_walk():
    @njit
    def forecast(x, z, p, work):
        x[0] += z[0] * p[0]

    @njit
    def loglik(x, y, p):
        v = p[1] * p[1]
        d = x[0] - y[0]
        return -0.5 * d * d / v - 0.5 * (LOG2PI + np.log(v))

    return Model("RandomWalk", "rw", 1, 1, 1, forecast, loglik, ("sys", "obs"),
                 ROOT / "Data/RandomWalk", meta=dict(kw=dict(), obs_stride=1))


# =====================================================================
# Lorenz-63（D=3, 全成分観測）
# =====================================================================
def lorenz63(dt=0.01, sigma=10.0, rho=28.0, beta=8.0 / 3.0, obs_interval=1, data_dir=None,
             burn_in=500, max_steps=2000, key="l63", init_obs=False):
    """obs_interval: 1 観測ステップの小ステップ数（ノイズは小ステップごと）。init_obs: 初期アンサンブルの中心を観測 y_0 に
    （l63s: RMPF 論文と同じ設定, Data/Lorenz63_sparse は y_0 を除いた残り）。"""
    oi = obs_interval

    @njit
    def forecast(x, z, p, work):
        s = p[0]
        a = x[0]; b = x[1]; c = x[2]
        k = 0
        for j in range(z.shape[0] // 3):
            da = sigma * (b - a)
            db = a * (rho - c) - b
            dc = a * b - beta * c
            a = a + dt * da + z[k] * s
            b = b + dt * db + z[k + 1] * s
            c = c + dt * dc + z[k + 2] * s
            k += 3
        x[0] = a; x[1] = b; x[2] = c

    @njit
    def loglik(x, y, p):
        v = p[1] * p[1]
        d2 = 0.0
        for q in range(3):
            d = x[q] - y[q]
            d2 += d * d
        return -0.5 * d2 / v - 0.5 * 3 * (LOG2PI + np.log(v))

    m = Model("Lorenz63", key, 3, oi, 3 * oi, forecast, loglik, ("sys", "obs"),
              data_dir or ROOT / "Data/Lorenz63", burn_in=burn_in, max_steps=max_steps,
              meta=dict(kw=dict(dt=dt, sigma=sigma, rho=rho, beta=beta), obs_stride=1))
    if init_obs:
        y0 = np.load(m.data_dir / "data.npz")["y0"]
        m.init_mean = lambda obs: np.asarray(y0, float).copy()
    return m


# =====================================================================
# Lorenz-96（D 次元, 偶数成分を観測）
# =====================================================================
def lorenz96(dim=40, F=8.0, dt=0.005, obs_interval=10, obs_stride=2, data_dir=None, obs_op="id"):
    """obs_op: "id"（観測 = 成分 + 雑音）または "abs"（観測 = |成分| + 雑音, particle flow の問題, Data/Lorenz96_abs）。"""
    D = dim
    oi = obs_interval
    stride = obs_stride
    nobs = (D + stride - 1) // stride
    ABS = obs_op == "abs"
    EXP = obs_op == "exp"
    assert obs_op in ("id", "abs", "exp")

    @njit
    def forecast(x, z, p, work):
        s = p[0]
        k = 0
        for j in range(oi):
            for d in range(D):
                work[d] = x[d]
            for d in range(D):
                dp1 = work[(d + 1) % D]; dm1 = work[(d - 1) % D]; dm2 = work[(d - 2) % D]
                x[d] = work[d] + dt * ((dp1 - dm2) * dm1 - work[d] + F) + z[k] * s
                k += 1

    @njit
    def loglik(x, y, p):
        v = p[1] * p[1]
        d2 = 0.0
        for q in range(0, D, stride):
            d = (abs(x[q]) if ABS else (np.exp(x[q] / 6.0) if EXP else x[q])) - y[q]
            d2 += d * d
        return -0.5 * d2 / v - 0.5 * nobs * (LOG2PI + np.log(v))

    key = {"id": "l96", "abs": "l96abs", "exp": "l96exp"}[obs_op]
    extra = dict(init_truth=True) if ABS else {}     # |x| 観測は符号が決まらないので初期アンサンブルを真値 + N(0, 2I) に（Hu & van Leeuwen 2021 §3）
    name = {"id": "Lorenz96", "abs": "Lorenz96_abs", "exp": "Lorenz96_exp"}[obs_op]
    return Model(name, key, D, oi, oi * D, forecast, loglik, ("sys", "obs"),
                 data_dir or ROOT / "Data" / name, burn_in=50, parallel=True,
                 meta=dict(obs_idx=np.arange(0, D, stride), periodic=True,
                           kw=dict(F=F, dt=dt), obs_stride=stride, obs_op=obs_op, **extra),
                 init_std=float(np.sqrt(2.0)) if ABS else 2.0)   # LPF 用: 観測する成分（観測 = 成分そのもの + ガウス雑音）


# =====================================================================
# modRSW（浅水方程式の問題, Kent+ 2017・GMD 2022）
# =====================================================================
def modrsw(data_dir=None):
    """状態 x (600,) = 予報格子 nx=200 の保存形 [h, hu, hr]。1 観測ステップ = 1 時間（0.144）。
    p = (sys, obs): sys = γa（モデル誤差 η ~ N(0, γa² diag Q) の倍率, η は h・hu だけ, IAU で 1 時間に配る）、
    obs = 観測誤差の倍率 κ（同化側で σ_type·κ を使う, 真値 1）。観測は h（8 点）、u = hu/h・r = hr/h（各 10 点）。
    初期アンサンブル: 中心 x0（data.npz）、標準偏差 (0.1, 0.05, 0)（GMD 式 16 の σ_ic）。"""
    from . import modrsw as MR
    dd = data_dir or ROOT / "Data" / "modRSW"
    meta = json.loads((dd / "metadata.json").read_text())
    NX = int(meta["nx"]); HOUR = float(meta["hour"])
    z = np.load(dd / "data.npz")
    qstd = np.ascontiguousarray(z["qstd"][:2 * NX])
    B = MR.topog(NX)
    dx = 1.0 / NX
    sh, su, sr = (float(v) for v in meta["obs_sigma"])
    oh = np.array(meta["obs_h_idx"], dtype=np.int64)
    ou = np.array(meta["obs_ur_idx"], dtype=np.int64)
    integ = MR.integrate_iau

    @njit
    def forecast(x, z, p, work):
        g = p[0]
        eh = np.empty(NX); ehu = np.empty(NX)
        for j in range(NX):
            eh[j] = g * qstd[j] * z[j]
            ehu[j] = g * qstd[NX + j] * z[NX + j]
        h = x[:NX].copy(); hu = x[NX:2 * NX].copy(); hr = x[2 * NX:].copy()
        integ(h, hu, hr, B, HOUR, dx, eh, ehu, np.empty((6, NX + 1)), np.empty((NX + 1, 3)),
              np.empty((NX + 1, 3)), np.empty(6))
        for j in range(NX):
            x[j] = h[j]; x[NX + j] = hu[j]; x[2 * NX + j] = hr[j]

    LCONST = -0.5 * (len(oh) * np.log(2 * np.pi * sh * sh) + len(ou) * np.log(2 * np.pi * su * su)
                     + len(ou) * np.log(2 * np.pi * sr * sr))
    NOB = len(oh) + 2 * len(ou)

    @njit
    def loglik(x, y, p):
        k = p[1]
        k2 = k * k
        s = 0.0
        for q in range(oh.shape[0]):
            j = oh[q]
            d = x[j] - y[j]
            s += d * d / (sh * sh)
        for q in range(ou.shape[0]):
            j = ou[q]
            hj = x[j]
            if not (hj > 0):                     # NaN（壊れた粒子, modrsw.MAX_SUB）も
                return -np.inf
            d = x[NX + j] / hj - y[NX + j]
            s += d * d / (su * su)
            d = x[2 * NX + j] / hj - y[2 * NX + j]
            s += d * d / (sr * sr)
        return -0.5 * s / k2 + LCONST - NOB * np.log(k)

    m = Model("modRSW", "modrsw", 3 * NX, 1, 2 * NX, forecast, loglik, ("sys", "obs"), dd, burn_in=0, parallel=True,
              meta=dict(kw=dict(nx=NX), nx=NX, obs_h=oh, obs_ur=ou, obs_sigma=(sh, su, sr), x0=z["x0"],
                        qstd=qstd, B=B, hour=HOUR,
                        # LPF（filters._lpf_spec）: 点 NX・変数 3。観測 h（種類 0）、u = hu/h（1）、r = hr/h（2）。
                        # jitter の倍率は Q の標準偏差（h・hu）、r には加えない（負の雨を作らない）。
                        lpf=dict(ncell=NX, nvar=3, ocell=np.concatenate([oh, ou, ou]),
                                 okind=np.concatenate([np.zeros(len(oh)), np.ones(len(ou)), np.full(len(ou), 2)]).astype(np.int64),
                                 oy=np.concatenate([oh, NX + ou, 2 * NX + ou]),
                                 osig=np.concatenate([np.full(len(oh), sh), np.full(len(ou), su), np.full(len(ou), sr)]),
                                 jsc=np.concatenate([qstd, np.zeros(NX)]))),
              init_std=np.concatenate([np.full(NX, 0.1), np.full(NX, 0.05), np.zeros(NX)]))
    m.init_mean = lambda obs: np.asarray(z["x0"], float).copy()
    return m


MODELS = {"rw": random_walk, "modrsw": modrsw, "l63": lorenz63, "l96": lorenz96,
          "l63s": lambda **kw: lorenz63(obs_interval=20, data_dir=ROOT / "Data/Lorenz63_sparse", burn_in=100,
                                        max_steps=None, key="l63s", init_obs=True, **kw),
          "l96abs": lambda **kw: lorenz96(obs_op="abs", **kw),
          "l96exp": lambda **kw: lorenz96(obs_op="exp", **kw)}


def get_model(key, **kw):
    return MODELS[key](**kw)
