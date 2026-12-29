# Data/src/RandomWalk.py
# Data generation script for the one-dimensional random walk
# - state (system) equation : x_t = x_{t-1} + v_t ,  v_t ~ N(0, system_noise_std^2)
# - observation equation    : y_t = x_t + w_t ,      w_t ~ N(0, obs_noise_std^2)
# - outputs true_states.parquet / observations.parquet / metadata.json
# - CSV can be written alongside if needed

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


def generate_random_walk(
    num_steps: int = 480,
    system_noise_std: float = 0.004 ** 0.5,
    x0: float = 0.0,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """
    Generate the true state sequence of the one-dimensional random walk.
        x_0 = x0
        x_t = x_{t-1} + v_t ,  v_t ~ N(0, system_noise_std^2)
    Returns an np.ndarray of shape (num_steps,), float64
    """
    if seed is not None:
        np.random.seed(seed)

    # increment of each step; the increment at t=0 is unused and x0 is the initial value
    increments = np.random.normal(0.0, system_noise_std, size=num_steps).astype(np.float64)
    increments[0] = 0.0
    x = x0 + np.cumsum(increments)
    return x


def make_observations(
    x_true: np.ndarray,
    obs_noise_std: float = 1.0,
    seed: Optional[int] = 123,
) -> np.ndarray:
    """
    Add observation noise to the true state sequence to form the observations.
        y_t = x_t + w_t ,  w_t ~ N(0, obs_noise_std^2)
    Returns an np.ndarray of shape (num_steps,), float64
    """
    if seed is not None:
        np.random.seed(seed)
    noise = np.random.normal(0.0, obs_noise_std, size=x_true.shape).astype(np.float64)
    return x_true + noise


def _ensure_parquet_engine() -> str:
    try:
        import pyarrow  # noqa
        return "pyarrow"
    except Exception:
        try:
            import fastparquet  # noqa
            return "fastparquet"
        except Exception as e:
            raise RuntimeError(
                "No Parquet engine found. Installing pyarrow is recommended: pip install pyarrow"
            ) from e


def generate_and_save_random_walk_dataset(
    num_steps: int = 480,
    system_noise_std: float = 0.004 ** 0.5,
    obs_noise_std: float = 1.0,
    x0: float = 0.0,
    output_dir: str = "RandomWalk",
    seed_traj: Optional[int] = 42,
    seed_obs: Optional[int] = 123,
    also_save_csv: bool = False,
) -> Dict[str, object]:
    """
    Generate the truth and the observations of the one-dimensional random walk
    and save them as Parquet (CSV optional).
    Returns a dict of metadata
    """
    os.makedirs(output_dir, exist_ok=True)
    engine = _ensure_parquet_engine()

    # 1) true state sequence
    x_true = generate_random_walk(
        num_steps=num_steps, system_noise_std=system_noise_std, x0=x0, seed=seed_traj
    )

    # 2) observation sequence
    x_obs = make_observations(x_true, obs_noise_std=obs_noise_std, seed=seed_obs)

    # 3) save (Parquet by default)
    t_index = np.arange(num_steps, dtype=np.int64)
    df_true = pd.DataFrame({"t_index": t_index, "x_true": x_true})
    df_obs  = pd.DataFrame({"t_index": t_index, "x_obs": x_obs})

    true_pq = os.path.join(output_dir, "true_states.parquet")
    obs_pq  = os.path.join(output_dir, "observations.parquet")
    df_true.to_parquet(true_pq, index=False, engine=engine)
    df_obs.to_parquet(obs_pq, index=False, engine=engine)

    if also_save_csv:
        df_true.to_csv(os.path.join(output_dir, "true_states.csv"), index=False)
        df_obs.to_csv(os.path.join(output_dir, "observations.csv"), index=False)

    # 4) metadata
    meta = {
        "model": "RandomWalk1D",
        "dim": 1,
        "num_steps": int(num_steps),
        "num_observations": int(num_steps),
        "system_noise_std": float(system_noise_std),
        "system_noise_var": float(system_noise_std ** 2),
        "obs_noise_std": float(obs_noise_std),
        "obs_noise_var": float(obs_noise_std ** 2),
        "x0": float(x0),
        "seed_traj": seed_traj,
        "seed_obs": seed_obs,
        "files": {
            "true_states_parquet": true_pq,
            "observations_parquet": obs_pq,
        },
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta


def _parse_args():
    # the default output directory is Data/RandomWalk, resolved from this script's location
    default_out = str(Path(__file__).resolve().parents[1] / "RandomWalk")

    ap = argparse.ArgumentParser(description="Generate 1D random-walk dataset")
    ap.add_argument("--num_steps", type=int, default=480)
    ap.add_argument("--system_noise_std", type=float, default=0.004 ** 0.5,
                    help="standard deviation of the system noise in the state equation; default sqrt(0.004) ~ 0.0632")
    ap.add_argument("--obs_noise_std", type=float, default=1.0,
                    help="standard deviation of the observation noise; default 1.0")
    ap.add_argument("--x0", type=float, default=0.0, help="initial state")
    ap.add_argument("--output_dir", type=str, default=default_out)
    ap.add_argument("--seed_traj", type=int, default=42)
    ap.add_argument("--seed_obs", type=int, default=123)
    ap.add_argument("--also_save_csv", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    meta = generate_and_save_random_walk_dataset(
        num_steps=args.num_steps,
        system_noise_std=args.system_noise_std,
        obs_noise_std=args.obs_noise_std,
        x0=args.x0,
        output_dir=args.output_dir,
        seed_traj=args.seed_traj,
        seed_obs=args.seed_obs,
        also_save_csv=args.also_save_csv,
    )
    print("Saved:", json.dumps(meta, indent=2, ensure_ascii=False))
