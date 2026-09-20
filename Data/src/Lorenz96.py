# SST/generate_l96_data.py
# Lorenz-96 sample data generation (Parquet by default)
# Output: true_states.parquet / observations.parquet / metadata.json
# CSV can be written alongside if needed

import os
import json
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd

# ---- Optional Numba (falls back to a pure numpy implementation if absent) ----
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def wrapper(f):
            return f
        return wrapper

@njit
def _integrate_l96_euler(x: np.ndarray, F: float, dt: float) -> np.ndarray:
    """
    One forward Euler step of Lorenz-96:
      x_i' = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F
    The periodic boundary is written with indices rather than roll
    """
    dim = x.size
    x_new = np.empty_like(x)
    for i in range(dim):
        ip1 = (i + 1) % dim
        im1 = (i - 1 + dim) % dim
        im2 = (i - 2 + dim) % dim
        dx = (x[ip1] - x[im2]) * x[im1] - x[i] + F
        x_new[i] = x[i] + dt * dx
    return x_new

@njit
def _generate_trajectory_numba(x0: np.ndarray, steps: int, F: float, dt: float, warmup_steps: int) -> np.ndarray:
    # warm-up
    x = x0.copy()
    for _ in range(warmup_steps):
        x = _integrate_l96_euler(x, F, dt)
    # main run
    X = np.empty((steps, x0.size), dtype=np.float64)
    X[0] = x
    for t in range(1, steps):
        X[t] = _integrate_l96_euler(X[t-1], F, dt)
    return X

def _generate_trajectory_numpy(x0: np.ndarray, steps: int, F: float, dt: float, warmup_steps: int,
                               system_noise_std: float = 0.0,
                               rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Pure numpy trajectory.

    With system_noise_std>0 an additive process noise is applied at every step,
    x <- x + dt*drift + sys*eps with eps ~ N(0,1). This matches the convention
    of the particle-filter forecast and applies no sqrt(dt) scaling. rng makes
    it reproducible.
    """
    if rng is None:
        rng = np.random.default_rng()
    sys = float(system_noise_std)
    x = x0.copy()
    dim = x.size
    for _ in range(warmup_steps):
        x_new = np.empty_like(x)
        for i in range(dim):
            ip1 = (i + 1) % dim
            im1 = (i - 1) % dim
            im2 = (i - 2) % dim
            dx = (x[ip1] - x[im2]) * x[im1] - x[i] + F
            x_new[i] = x[i] + dt * dx
        if sys > 0.0:
            x_new = x_new + sys * rng.standard_normal(dim)
        x = x_new
    # main run
    X = np.empty((steps, dim), dtype=np.float64)
    X[0] = x
    for t in range(1, steps):
        x_prev = X[t-1]
        x_new = np.empty_like(x_prev)
        for i in range(dim):
            ip1 = (i + 1) % dim
            im1 = (i - 1) % dim
            im2 = (i - 2) % dim
            dx = (x_prev[ip1] - x_prev[im2]) * x_prev[im1] - x_prev[i] + F
            x_new[i] = x_prev[i] + dt * dx
        if sys > 0.0:
            x_new = x_new + sys * rng.standard_normal(dim)
        X[t] = x_new
    return X

def generate_true_trajectory_l96(
    steps: int = 20_000,
    dim: int = 40,
    F: float = 8.0,
    dt: float = 0.005,
    warmup_steps: int = 2_000,
    system_noise_std: float = 0.0,
    x0: Optional[np.ndarray] = None,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """
    Generate the true Lorenz-96 trajectory, warm-up included. With
    system_noise_std>0 the trajectory is stochastic (an SDE).
    Returns an array of shape (steps, dim), float64. The default initial state
    is x[:] = 8.0 with x[19] = 8.008
    """
    if x0 is None:
        x0 = np.full(dim, 8.0, dtype=np.float64)
        j = min(19, dim - 1)
        x0[j] = 8.008
    # with process noise, use the numpy implementation with a seeded Generator, avoiding numba's built-in RNG for reproducibility
    rng = np.random.default_rng(seed)
    return _generate_trajectory_numpy(x0, steps, F, dt, warmup_steps,
                                      system_noise_std=system_noise_std, rng=rng)

def _ensure_parquet_engine() -> str:
    try:
        import pyarrow  # noqa
        return "pyarrow"
    except Exception:
        try:
            import fastparquet  # noqa
            return "fastparquet"
        except Exception as e:
            raise RuntimeError("No Parquet engine found. Installing pyarrow is recommended: pip install pyarrow") from e

def _make_observations(
    X: np.ndarray,
    obs_interval: int = 10,
    obs_noise_std: float = 1.5,
    obs_mask: Optional[np.ndarray] = None,
    seed: Optional[int] = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate observations from the true trajectory X
    - observe every obs_interval steps
    - an observation is the full-dimensional truth plus N(0, sigma^2)
    - even when obs_mask is given, the full dimension is saved, which is
      easier to reuse
      * the mask is meant to be applied when filtering
    Returns (true_states, observations, obs_indices)
    """
    if seed is not None:
        np.random.seed(seed)

    T, D = X.shape
    idx = np.arange(0, T, obs_interval, dtype=np.int64)
    true_states = X[idx].copy()

    noise = np.random.normal(0.0, obs_noise_std, size=true_states.shape).astype(np.float64)
    obs_full = true_states + noise

    # change here to save the masked dimension instead; the default saves the full dimension
    return true_states, obs_full, idx

def generate_and_save_l96_dataset(
    steps: int = 20_000,
    dim: int = 40,
    F: float = 8.0,
    dt: float = 0.005,
    warmup_steps: int = 2_000,
    obs_interval: int = 10,
    obs_noise_std: float = 1.5,
    system_noise_std: float = 0.0,
    obs_mask: Optional[np.ndarray] = None,   # accepted for future use, but the full dimension is saved
    output_dir: str = "Lorenz96_data",
    seed_traj: Optional[int] = 42,
    seed_obs: Optional[int] = 123,
    also_save_csv: bool = False,
) -> Dict[str, object]:
    """
    Generate the true Lorenz-96 trajectory and its observations, and save them
    as Parquet (CSV optional)
    Output:
      - true_states.parquet: columns = t_index, x0..x{dim-1}
      - observations.parquet: columns = t_index, x0_obs..x{dim-1}_obs
      - metadata.json
    """
    os.makedirs(output_dir, exist_ok=True)
    engine = _ensure_parquet_engine()

    # 1) true trajectory, with process noise
    X = generate_true_trajectory_l96(
        steps=steps, dim=dim, F=F, dt=dt, warmup_steps=warmup_steps,
        system_noise_std=system_noise_std, seed=seed_traj
    )

    # 2) generate observations (saved in full dimension)
    true_states, observations, obs_idx = _make_observations(
        X, obs_interval=obs_interval, obs_noise_std=obs_noise_std, obs_mask=obs_mask, seed=seed_obs
    )

    # 3) save (Parquet by default)
    true_cols = [f"x{i}" for i in range(dim)]
    obs_cols  = [f"{c}_obs" for c in true_cols]

    df_true = pd.DataFrame(true_states, columns=true_cols)
    df_true.insert(0, "t_index", obs_idx)

    df_obs = pd.DataFrame(observations, columns=obs_cols)
    df_obs.insert(0, "t_index", obs_idx)

    true_pq = os.path.join(output_dir, "true_states.parquet")
    obs_pq  = os.path.join(output_dir, "observations.parquet")
    df_true.to_parquet(true_pq, index=False, engine=engine)
    df_obs.to_parquet(obs_pq, index=False, engine=engine)

    if also_save_csv:
        df_true.to_csv(os.path.join(output_dir, "true_states.csv"), index=False)
        df_obs.to_csv(os.path.join(output_dir, "observations.csv"), index=False)

    # 4) metadata
    meta = {
        "model": "Lorenz96",
        "dim": dim,
        "steps": steps,
        "F": F,
        "dt": dt,
        "warmup_steps": warmup_steps,
        "obs_interval": obs_interval,
        "obs_noise_std": obs_noise_std,
        "system_noise_std": system_noise_std,
        "num_observations": int(len(obs_idx)),
        "seed_traj": seed_traj,
        "seed_obs": seed_obs,
        "files": {
            "true_states_parquet": true_pq,
            "observations_parquet": obs_pq,
        }
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return meta

# ---- Standalone run ----
if __name__ == "__main__":
    meta = generate_and_save_l96_dataset(
        steps=20_000,
        dim=40,
        F=8.0,
        dt=0.005,
        warmup_steps=2_000,
        obs_interval=10,
        obs_noise_std=1.5,
        output_dir="Sample_data/Lorenz96",
        seed_traj=42,
        seed_obs=123,
        also_save_csv=False,   # set True to also write CSV
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
