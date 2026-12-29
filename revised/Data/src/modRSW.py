# -*- coding: utf-8 -*-
"""modRSW の双子実験データ（浅水方程式の問題）。設定は Kent+ GMD 投稿 2022（Table 2）に合わせ、期間だけ延ばす。
- 真値: nx=400 で初期値（GMD 式 15）から積分。最初の 240 時間（10 日）は捨てる（平均流速が落ち着くまで）。
  その後の 720 時間（30 日）を 1 時間ごとに記録し、2 セルずつ平均して予報格子 nx=200 の保存形 (h, hu, hr) にする。
- 観測（GMD §4.2）: h は 25 点ごと（8 点）、u = hu/h と r = hr/h は 20 点ごと（各 10 点）、計 28。
  誤差 σ = (0.05, 0.02, 0.003)。負の観測は h → 0.001、r → 0（GMD の品質管理）。保存は長さ 600 のベクトル（観測しない成分は NaN）。
- モデル誤差の共分散 Q（GMD §3.4）: 捨てる期間の最後の 48 時間の各時刻から、真値（nx=400, 平均して nx=200 に）と
  nx=200 の 1 時間予報の差を取り、成分ごとの不偏分散（対角のみ, r の成分は 0）。qstd = sqrt(diag Q) を保存。
- metadata の system_noise_std = γa（GMD のよく調整された値 0.15, 参考値）、obs_noise_std = 観測誤差の倍率 κ（真値 1）。
- 初期アンサンブルの中心 x0 = 捨てる期間の最後（記録の 1 時間前）の真値（nx=200 に平均）。"""
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATA.parent))
from prs import modrsw as M  # noqa: E402

NX_TR, NX = 400, 200
HOUR = 0.144
SPIN, T = 240, 720
NQ = 48
SIG = (0.05, 0.02, 0.003)
SEED_OBS = 2026
OBS_H = np.arange(0, NX, 25)
OBS_UR = np.arange(0, NX, 20)


def _work(nx):
    return np.empty((6, nx + 1)), np.empty((nx + 1, 3)), np.empty((nx + 1, 3)), np.empty(6)


def _hour(U, B, nx):
    h, hu, hr = (U[k].copy() for k in range(3))
    M.integrate(h, hu, hr, B, 0.0, HOUR, 1.0 / nx, *_work(nx))
    return np.array([h, hu, hr])


def main():
    Btr, Bfc = M.topog(NX_TR), M.topog(NX)
    U = M.init_state(Btr)
    nat = []
    for k in range(SPIN + T):
        U = _hour(U, Btr, NX_TR)
        nat.append(M.coarsen(U, NX_TR // NX))
    nat = np.array(nat)                                       # (SPIN+T, 3, NX), nat[k] = k+1 時間後
    # Q: 時刻 SPIN-NQ-1 .. SPIN-2 から 1 時間予報（nx=200）と真値の差
    D = np.array([nat[k + 1] - _hour(nat[k], Bfc, NX) for k in range(SPIN - NQ - 1, SPIN - 1)])
    q = D.var(axis=0, ddof=1)
    q[2] = 0.0
    qstd = np.sqrt(q).reshape(-1)
    x0 = nat[SPIN - 1].reshape(-1)
    truth = nat[SPIN:].reshape(T, -1)                        # (T, 600) = [h, hu, hr]
    rng = np.random.default_rng(SEED_OBS)
    obs = np.full((T, 3 * NX), np.nan)
    h, hu, hr = truth[:, :NX], truth[:, NX:2 * NX], truth[:, 2 * NX:]
    obs[:, OBS_H] = np.maximum(h[:, OBS_H] + SIG[0] * rng.standard_normal((T, len(OBS_H))), 0.001)
    obs[:, NX + OBS_UR] = hu[:, OBS_UR] / h[:, OBS_UR] + SIG[1] * rng.standard_normal((T, len(OBS_UR)))
    obs[:, 2 * NX + OBS_UR] = np.maximum(hr[:, OBS_UR] / h[:, OBS_UR] + SIG[2] * rng.standard_normal((T, len(OBS_UR))), 0.0)
    out = DATA / "modRSW"
    out.mkdir(exist_ok=True)
    np.savez(out / "data.npz", obs=obs, truth=truth, x0=x0, qstd=qstd)
    meta = dict(model="modRSW", nx=NX, nx_truth=NX_TR, hour=HOUR, spinup_hours=SPIN, steps=T, obs_interval_hours=1,
                obs_sigma=list(SIG), obs_noise_std=1.0, obs_h_idx=OBS_H.tolist(), obs_ur_idx=OBS_UR.tolist(), seed_obs=SEED_OBS,
                q_from_hours=[SPIN - NQ, SPIN - 1], system_noise_std=0.15, source="Kent+ GMD 2022 Table 2; prs/modrsw.py",
                files=dict(data_npz=str(out / "data.npz")))
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    rz = truth[:, 2 * NX:] / truth[:, :NX]
    print("truth", truth.shape, "h", truth[:, :NX].min(), truth[:, :NX].max(), "r max", rz.max(),
          "frac r>0.003", (rz > 0.003).mean())
    print("qstd h mean", qstd[:NX].mean(), "max", qstd[:NX].max(), "hu mean", qstd[NX:2 * NX].mean())
    print("obs r == 0 fraction", np.mean(obs[:, 2 * NX + OBS_UR] == 0))
    # 予報モデル単独（ノイズなし, 同化なし）の誤差の伸び: x0 から nx=200 で回した軌道と真値の RMSE
    Uf = x0.reshape(3, NX)
    for k in range(24):
        Uf = _hour(Uf, Bfc, NX)
        if k in (0, 2, 5, 11, 23):
            e = Uf - truth[k].reshape(3, NX)
            print(f"free forecast +{k + 1}h rmse h {np.sqrt(np.mean(e[0] ** 2)):.4f} hu {np.sqrt(np.mean(e[1] ** 2)):.4f}")


if __name__ == "__main__":
    main()
