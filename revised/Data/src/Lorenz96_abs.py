"""Nonlinear Lorenz-96 observations. Save all 40 components.
The LPF uses all absolute values. The PFF uses 20 exponential observations.
"""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1]
OBS_STD = 1.0
SEED_OBS = 124
# exp(x/6) 版（Hu & van Leeuwen 2021 の H_exp, 誤差分散 0.01 → σ_o = 0.1）
EXP_STD = 0.1
SEED_EXP = 125


def main_exp():
    src = np.load(DATA / "Lorenz96" / "data.npz")
    truth = src["truth"]
    rng = np.random.default_rng(SEED_EXP)
    obs = np.exp(truth / 6.0) + EXP_STD * rng.standard_normal(truth.shape)
    out = DATA / "Lorenz96_exp"
    out.mkdir(exist_ok=True)
    np.savez(out / "data.npz", obs=obs, truth=truth)
    meta = json.loads((DATA / "Lorenz96" / "metadata.json").read_text())
    meta.update(model="Lorenz96_exp", obs_operator="exp(x/6)", obs_noise_std=EXP_STD, seed_obs=SEED_EXP,
                truth_from="Data/Lorenz96/data.npz", files=dict(data_npz=str(out / "data.npz")))
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(obs.shape, meta["system_noise_std"], EXP_STD)


def main():
    src = np.load(DATA / "Lorenz96" / "data.npz")
    truth = src["truth"]
    rng = np.random.default_rng(SEED_OBS)
    obs = np.abs(truth) + OBS_STD * rng.standard_normal(truth.shape)
    out = DATA / "Lorenz96_abs"
    out.mkdir(exist_ok=True)
    np.savez(out / "data.npz", obs=obs, truth=truth)
    meta = json.loads((DATA / "Lorenz96" / "metadata.json").read_text())
    meta.update(model="Lorenz96_abs", obs_operator="abs", obs_noise_std=OBS_STD, seed_obs=SEED_OBS,
                truth_from="Data/Lorenz96/data.npz", files=dict(data_npz=str(out / "data.npz")))
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(obs.shape, meta["system_noise_std"], OBS_STD)


if __name__ == "__main__":
    main()
    main_exp()
