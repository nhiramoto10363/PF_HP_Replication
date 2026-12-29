# Data/src/RandomWalk.py
# 1次元ランダムウォークのデータ生成スクリプト
# - 状態（システム）方程式 : x_t = x_{t-1} + v_t ,  v_t ~ N(0, system_noise_std^2)
# - 観測方程式             : y_t = x_t + w_t ,      w_t ~ N(0, obs_noise_std^2)
# - true_states.parquet / observations.parquet / metadata.json を出力
# - CSV も任意で同時出力可能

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
    1次元ランダムウォークの真の状態列を生成。
        x_0 = x0
        x_t = x_{t-1} + v_t ,  v_t ~ N(0, system_noise_std^2)
    戻り値: shape=(num_steps,) の np.ndarray（float64）
    """
    if seed is not None:
        np.random.seed(seed)

    # 各ステップの増分（t=0 の増分は使わず x0 を初期値とする）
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
    真の状態列に観測ノイズを加えて観測列を生成。
        y_t = x_t + w_t ,  w_t ~ N(0, obs_noise_std^2)
    戻り値: shape=(num_steps,) の np.ndarray（float64）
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
                "Parquet エンジンが見つかりません。`pip install pyarrow` を推奨します。"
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
    1次元ランダムウォークの真値と観測を生成し Parquet で保存（CSV も任意）。
    戻り値: メタ情報 dict
    """
    os.makedirs(output_dir, exist_ok=True)
    engine = _ensure_parquet_engine()

    # 1) 真の状態列
    x_true = generate_random_walk(
        num_steps=num_steps, system_noise_std=system_noise_std, x0=x0, seed=seed_traj
    )

    # 2) 観測列
    x_obs = make_observations(x_true, obs_noise_std=obs_noise_std, seed=seed_obs)

    # 3) 保存（Parquet をデフォルト）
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

    # 4) メタデータ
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
    # 既定の出力先は Data/RandomWalk（このスクリプトの位置から解決）
    default_out = str(Path(__file__).resolve().parents[1] / "RandomWalk")

    ap = argparse.ArgumentParser(description="Generate 1D random-walk dataset")
    ap.add_argument("--num_steps", type=int, default=480)
    ap.add_argument("--system_noise_std", type=float, default=0.004 ** 0.5,
                    help="システムノイズ（状態方程式）の標準偏差。既定 sqrt(0.004)≈0.0632")
    ap.add_argument("--obs_noise_std", type=float, default=1.0,
                    help="観測ノイズの標準偏差。既定 1.0")
    ap.add_argument("--x0", type=float, default=0.0, help="初期状態")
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
