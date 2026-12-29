# SST/generate_l63_data.py
# Lorenz-63 data generation script, writing Parquet by default
# - outputs true_states.parquet / observations.parquet / metadata.json
# - CSV can be written alongside if needed
# - works with or without Numba

import os
import json
from typing import Tuple, Optional, Dict

import numpy as np
import pandas as pd

# --- use numba when available, otherwise fall back to pure numpy ---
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
def _integrate_l63_step(x: np.ndarray, dt: float, sigma: float, rho: float, beta: float) -> np.ndarray:
    """One forward Euler step of Lorenz-63"""
    dx = sigma * (x[1] - x[0])
    dy = x[0] * (rho - x[2]) - x[1]
    dz = x[0] * x[1] - beta * x[2]
    return np.array([x[0] + dt * dx, x[1] + dt * dy, x[2] + dt * dz], dtype=np.float64)

@njit
def _generate_trajectory_numba(x0: np.ndarray, steps: int, dt: float,
                               sigma: float, rho: float, beta: float,
                               warmup_steps: int) -> np.ndarray:
    """Numba implementation: generate steps samples of the true trajectory after a warm-up"""
    # warm-up
    x = x0.copy()
    for _ in range(warmup_steps):
        x = _integrate_l63_step(x, dt, sigma, rho, beta)

    # main run
    X = np.zeros((steps, 3), dtype=np.float64)
    X[0] = x
    for t in range(1, steps):
        X[t] = _integrate_l63_step(X[t-1], dt, sigma, rho, beta)
    return X

def _generate_trajectory_numpy(x0: np.ndarray, steps: int, dt: float,
                               sigma: float, rho: float, beta: float,
                               warmup_steps: int,
                               system_noise_std: float = 0.0,
                               rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """NumPy implementation.

    With system_noise_std>0 an additive process noise is applied at every step,
    x <- x + dt*drift + sys*eps with eps ~ N(0,1). This matches the convention
    of the particle-filter forecast and applies no sqrt(dt) scaling. rng makes
    it reproducible.
    """
    if rng is None:
        rng = np.random.default_rng()
    sys = float(system_noise_std)

    # warm-up, with process noise
    x = x0.copy()
    for _ in range(warmup_steps):
        dx = sigma * (x[1] - x[0])
        dy = x[0] * (rho - x[2]) - x[1]
        dz = x[0] * x[1] - beta * x[2]
        x = x + dt * np.array([dx, dy, dz], dtype=np.float64)
        if sys > 0.0:
            x = x + sys * rng.standard_normal(3)

    # main run
    X = np.zeros((steps, 3), dtype=np.float64)
    X[0] = x
    for t in range(1, steps):
        x_prev = X[t-1]
        dx = sigma * (x_prev[1] - x_prev[0])
        dy = x_prev[0] * (rho - x_prev[2]) - x_prev[1]
        dz = x_prev[0] * x_prev[1] - beta * x_prev[2]
        x_new = x_prev + dt * np.array([dx, dy, dz], dtype=np.float64)
        if sys > 0.0:
            x_new = x_new + sys * rng.standard_normal(3)
        X[t] = x_new
    return X

def generate_true_trajectory_l63(
    steps: int = 50_000,
    dt: float = 0.01,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8/3,
    warmup_steps: int = 1_000,
    system_noise_std: float = 0.0,
    x0: Optional[np.ndarray] = None,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """
    Generate the true Lorenz-63 trajectory, warm-up included. With
    system_noise_std>0 the trajectory is stochastic (an SDE).
    Returns an np.ndarray of shape (steps,3), float64
    """
    if x0 is None:
        x0 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    else:
        x0 = np.asarray(x0, dtype=np.float64)
    # with process noise, use the numpy implementation with a seeded Generator, avoiding numba's built-in RNG for reproducibility
    rng = np.random.default_rng(seed)
    return _generate_trajectory_numpy(x0, steps, dt, sigma, rho, beta, warmup_steps,
                                      system_noise_std=system_noise_std, rng=rng)

def _make_observations(
    X: np.ndarray,
    obs_interval: int = 20,
    obs_noise_std: float = 1.0,
    obs_dim: Optional[int] = None,
    seed: Optional[int] = 123,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate observations from the true trajectory X.
    - observe every obs_interval steps
    - observation noise ~ N(0, obs_noise_std^2)
    - obs_dim=1 observes the x component only; None or 3 observes all three
    Returns (true_states, observations, obs_indices)
    """
    if seed is not None:
        np.random.seed(seed)

    T, D = X.shape
    indices = np.arange(0, T, obs_interval, dtype=np.int64)
    true_states = X[indices].copy()

    if obs_dim is None or obs_dim >= D:
        obs_dim = D

    obs = true_states.copy()
    noise = np.random.normal(0.0, obs_noise_std, size=(len(indices), obs_dim)).astype(np.float64)

    if obs_dim == 1:
        obs = true_states[:, [0]] + noise  # x component only
    else:
        obs[:, :obs_dim] = obs[:, :obs_dim] + noise

    return true_states, obs, indices

def _ensure_parquet_engine():
    # either pyarrow or fastparquet is required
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

def generate_and_save_l63_dataset(
    steps: int = 50_000,
    dt: float = 0.01,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8/3,
    warmup_steps: int = 1_000,
    obs_interval: int = 20,
    obs_noise_std: float = 1.0,
    system_noise_std: float = 0.0,
    obs_dim: Optional[int] = None,  # None or 3: observe all three dimensions; 1: x only
    output_dir: str = "Lorenz63_data",
    seed_traj: Optional[int] = 42,
    seed_obs: Optional[int] = 123,
    also_save_csv: bool = False,
) -> Dict[str, object]:
    """
    Generate the true Lorenz-63 trajectory and its observations, and save them
    as Parquet (CSV optional).
    With system_noise_std>0 the dynamics are stochastic, consistent with the
    particle filter: x <- x + dt*drift + sys*eps.
    Returns a dict of metadata
    """
    os.makedirs(output_dir, exist_ok=True)
    engine = _ensure_parquet_engine()

    # 1) true trajectory, with process noise
    X = generate_true_trajectory_l63(
        steps=steps, dt=dt, sigma=sigma, rho=rho, beta=beta,
        warmup_steps=warmup_steps, system_noise_std=system_noise_std, seed=seed_traj
    )

    # 2) generate observations
    true_states, observations, obs_idx = _make_observations(
        X, obs_interval=obs_interval, obs_noise_std=obs_noise_std,
        obs_dim=obs_dim, seed=seed_obs
    )

    # 3) save (Parquet by default)
    df_true = pd.DataFrame(true_states, columns=["x", "y", "z"])
    df_true.insert(0, "t_index", obs_idx)  # keep the original time index

    # build the observation columns according to obs_dim
    if observations.shape[1] == 1:
        df_obs = pd.DataFrame(observations, columns=["x_obs"])
    else:
        df_obs = pd.DataFrame(observations, columns=["x_obs", "y_obs", "z_obs"])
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
        "model": "Lorenz63",
        "dim": 3,
        "steps": steps,
        "dt": dt,
        "sigma": sigma,
        "rho": rho,
        "beta": beta,
        "warmup_steps": warmup_steps,
        "obs_interval": obs_interval,
        "obs_noise_std": obs_noise_std,
        "system_noise_std": system_noise_std,
        "obs_dim": observations.shape[1],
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

# ---- Example standalone run ----
if __name__ == "__main__":
    meta = generate_and_save_l63_dataset(
        steps=50_000,
        dt=0.01,
        sigma=10.0,
        rho=28.0,
        beta=8/3,
        warmup_steps=1_000,
        obs_interval=1,
        obs_noise_std=1.0,
        obs_dim=None,           # observe all three dimensions (x,y,z)
        output_dir="Sample_data/Lorenz63",
        seed_traj=42,
        seed_obs=123,
        also_save_csv=False,     # set True to also write CSV
    )
    print("Saved:", json.dumps(meta, indent=2, ensure_ascii=False))
