# -*- coding: utf-8 -*-
"""
Regeneration of the datasets with the adjusted true system noise (single source of truth)
====================================================
2026-07-22: the true system noise is adjusted and the datasets of the three
models are regenerated, so that the hyperparameter searches are compared
fairly. The observation noise and every other generation setting (steps,
seeds, dynamical parameters) are unchanged.

  - RW  : true sys 0.05 -> 0.15 (a small scale, slightly below obs=0.2)
  - L63 : true sys 0.25 -> 0.3
  - L96 : true sys 0.25 -> 0.3 (0.5 made the L96 SDE diverge, so it was reduced to 0.3)

Writes to Data/<Model>/, overwriting the production data. Reproducible with
no arguments.
Run with `python Data/src/regenerate_datasets.py`; no PYTHONPATH needed.
"""
import json
from pathlib import Path

from RandomWalk import generate_and_save_random_walk_dataset
from Lorenz63 import generate_and_save_l63_dataset
from Lorenz96 import generate_and_save_l96_dataset

DATA = Path(__file__).resolve().parents[1]  # .../Data


def main():
    # --- RandomWalk (small scale, true sys=0.15, obs=0.2, 1500 steps) ---
    m_rw = generate_and_save_random_walk_dataset(
        num_steps=1500,
        system_noise_std=0.15,
        obs_noise_std=0.2,
        x0=0.0,
        output_dir=str(DATA / "RandomWalk"),
        seed_traj=42, seed_obs=123,
    )
    print("[rw ]", m_rw["system_noise_std"], m_rw["obs_noise_std"])

    # --- Lorenz-63 (true sys=0.5, obs=1.0) ---
    m_l63 = generate_and_save_l63_dataset(
        steps=50_000, dt=0.01, sigma=10.0, rho=28.0, beta=8 / 3,
        warmup_steps=1_000, obs_interval=1,
        obs_noise_std=1.0, system_noise_std=0.3, obs_dim=None,
        output_dir=str(DATA / "Lorenz63"),
        seed_traj=42, seed_obs=123,
    )
    print("[l63]", m_l63["system_noise_std"], m_l63["obs_noise_std"])

    # --- Lorenz-96 (true sys=0.5, obs=1.5) ---
    m_l96 = generate_and_save_l96_dataset(
        steps=20_000, dim=40, F=8.0, dt=0.005,
        warmup_steps=2_000, obs_interval=10,
        obs_noise_std=1.5, system_noise_std=0.3,
        output_dir=str(DATA / "Lorenz96"),
        seed_traj=42, seed_obs=123,
    )
    print("[l96]", m_l96["system_noise_std"], m_l96["obs_noise_std"])


if __name__ == "__main__":
    main()
