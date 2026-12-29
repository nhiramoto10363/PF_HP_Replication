"""Rebuild the seven NPZ inputs, or check them in a temporary directory."""
import argparse
import tempfile

import numpy as np
import pandas as pd

from pathlib import Path

from RandomWalk import generate_and_save_random_walk_dataset
from Lorenz63 import generate_and_save_l63_dataset
from Lorenz96 import generate_and_save_l96_dataset

DATA = Path(__file__).resolve().parents[1]  # .../Data


def base_data(DATA):
    # --- RandomWalk（小スケール, 真 sys=0.15, obs=0.2, 1500 step）---
    m_rw = generate_and_save_random_walk_dataset(
        num_steps=1500,
        system_noise_std=0.15,
        obs_noise_std=0.2,
        x0=0.0,
        output_dir=str(DATA / "RandomWalk"),
        seed_traj=42, seed_obs=123,
    )
    print("[rw ]", m_rw["system_noise_std"], m_rw["obs_noise_std"])

    # --- Lorenz63（真 sys=0.3, obs=1.0）---
    m_l63 = generate_and_save_l63_dataset(
        steps=50_000, dt=0.01, sigma=10.0, rho=28.0, beta=8 / 3,
        warmup_steps=1_000, obs_interval=1,
        obs_noise_std=1.0, system_noise_std=0.3, obs_dim=None,
        output_dir=str(DATA / "Lorenz63"),
        seed_traj=42, seed_obs=123,
    )
    print("[l63]", m_l63["system_noise_std"], m_l63["obs_noise_std"])

    # --- Lorenz96（真 sys=0.3, obs=1.5）---
    m_l96 = generate_and_save_l96_dataset(
        steps=20_000, dim=40, F=8.0, dt=0.005,
        warmup_steps=2_000, obs_interval=10,
        obs_noise_std=1.5, system_noise_std=0.3,
        output_dir=str(DATA / "Lorenz96"),
        seed_traj=42, seed_obs=123,
    )
    print("[l96]", m_l96["system_noise_std"], m_l96["obs_noise_std"])


def regenerate(folder):
    # The first three generators share the format used for the preprint.
    base_data(folder)
    for name in ("RandomWalk", "Lorenz63", "Lorenz96"):
        path = folder / name
        def read_array(filename):
            df = pd.read_parquet(path / filename)
            return df.drop(columns=["t_index"], errors="ignore").to_numpy(np.float64)
        np.savez(path / "data.npz", obs=read_array("observations.parquet"),
                 truth=read_array("true_states.parquet"))

    # Reproduce the noise-free trajectory used for sparse Lorenz-63.
    # The observation at time zero initializes the ensemble.
    from Lorenz63 import generate_true_trajectory_l63
    truth = generate_true_trajectory_l63(steps=50000, warmup_steps=1000,
                                         dt=0.01, system_noise_std=0.0)[::20]
    obs = truth + np.random.RandomState(42).normal(size=truth.shape)
    path = folder / "Lorenz63_sparse"
    path.mkdir(exist_ok=True)
    np.savez(path / "data.npz", obs=obs[1:], truth=truth[1:], y0=obs[0])

    import Lorenz96_abs
    import modRSW
    Lorenz96_abs.DATA = modRSW.DATA = folder
    Lorenz96_abs.main()
    Lorenz96_abs.main_exp()
    modRSW.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compare all arrays without modifying the bundled data")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        regenerate(scratch)
        for folder in sorted(scratch.iterdir()):
            if not folder.is_dir():
                continue
            target = DATA / folder.name / "data.npz"
            with np.load(folder / "data.npz") as new:
                if args.check:
                    with np.load(target) as ref:
                        assert set(ref.files) == set(new.files), folder.name
                        for key in ref.files:
                            np.testing.assert_array_equal(new[key], ref[key],
                                                          err_msg=f"{folder.name}/{key}")
                    print("Verified", folder.name)
                else:
                    target.parent.mkdir(exist_ok=True)
                    np.savez(target, **new)
                    print("Wrote", target)


if __name__ == "__main__":
    main()
