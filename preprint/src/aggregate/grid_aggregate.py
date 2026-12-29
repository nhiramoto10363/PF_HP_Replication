# -*- coding: utf-8 -*-
"""Aggregation of the grid-search sweep.

Collects the per-seed CSV files under Results/grid_search/ and writes (i) the
grid-best of each seed and (ii) the seed-averaged landscape together with its
grid-best. The L96 grid-best fluctuates with the seed, so several seeds are
used to stabilize it. Can also be called on its own after the seeds have been
run; the grid evaluation itself lives in estimate/driver_grid and driver_rpf.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # put src/ on the import path
import numpy as np
import pandas as pd

from system_models import ROOT

GRID_DIR = ROOT / "Results" / "grid_search"


def aggregate_grid_sweep(key):
    """Aggregate the per-seed CSV files of the noise (sys/obs) grid.

    Writes (i) the grid-best of each seed and (ii) the seed-averaged logZ
    landscape with its grid-best, to Results/grid_search/.
    """
    files = sorted(GRID_DIR.glob(f"grid_reference_{key}_seed*.csv"))
    if not files:
        print(f"  skip aggregate: no grid_reference_{key}_seed*.csv in {GRID_DIR}")
        return
    frames = [pd.read_csv(f) for f in files]
    alld = pd.concat(frames, ignore_index=True)

    # (i) grid-best of each seed: the config with the largest logZ
    best_rows = []
    for seed, d in alld.groupby("seed"):
        b = d.loc[d["logZ"].idxmax()]
        best_rows.append(dict(seed=int(seed), best_sys=float(b["sys"]), best_obs=float(b["obs"]),
                              best_logZ=float(b["logZ"]), best_rmse=float(b["rmse"])))
    best_df = pd.DataFrame(best_rows).sort_values("seed")
    best_csv = GRID_DIR / f"grid_sweep_{key}_best_per_seed.csv"
    best_df.to_csv(best_csv, index=False)

    # (ii) seed-averaged landscape; non-finite logZ is treated as NaN and excluded, so a diverged seed does not drag the mean
    alld["logZ_f"] = alld["logZ"].where(np.isfinite(alld["logZ"]))
    agg = (alld.groupby(["cfg", "sys", "obs"], as_index=False)
           .agg(logZ_mean=("logZ_f", "mean"), logZ_std=("logZ_f", "std"),
                n_finite=("logZ_f", "count"), n_seed=("seed", "nunique"),
                rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std")))
    gi = agg["logZ_mean"].idxmax()
    agg["is_mean_grid_best"] = agg.index == gi
    mean_csv = GRID_DIR / f"grid_sweep_{key}_mean.csv"
    agg.to_csv(mean_csv, index=False)

    # summary: how much the grid-best selection fluctuates, and the averaged grid-best
    sel = best_df.groupby(["best_sys", "best_obs"]).size().sort_values(ascending=False)
    mb = agg.loc[gi]
    print(f"\n===== grid sweep summary: {key} ({len(files)} seeds) =====")
    print("grid-best selection frequency across seeds (sys,obs):")
    for (s, o), cnt in sel.items():
        print(f"  (sys={s:g}, obs={o:g}): {cnt}/{len(best_df)} seeds")
    print(f"seed-averaged grid-best = (sys={mb['sys']:g}, obs={mb['obs']:g})  "
          f"logZ_mean={mb['logZ_mean']:.2f} ± {mb['logZ_std']:.2f} "
          f"(n_finite={int(mb['n_finite'])}/{int(mb['n_seed'])})  rmse_mean={mb['rmse_mean']:.4f}")
    print(f"[+] Saved: {best_csv}")
    print(f"[+] Saved: {mean_csv}")


def aggregate_rpf_grid_sweep(key):
    """Aggregate the per-seed CSV files of the bandwidth (RPF c) grid.

    Writes (i) the grid-best c of each seed and (ii) the seed-averaged logZ(c)
    curve with its grid-best, to Results/grid_search/.
    """
    files = sorted(GRID_DIR.glob(f"rpf_grid_{key}_seed*.csv"))
    if not files:
        print(f"  skip aggregate: no rpf_grid_{key}_seed*.csv in {GRID_DIR}")
        return
    alld = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    # (i) grid-best of each seed: the c with the largest logZ
    best_rows = []
    for seed, d in alld.groupby("seed"):
        b = d.loc[d["logZ"].idxmax()]
        best_rows.append(dict(seed=int(seed), best_c=float(b["c"]),
                              best_logZ=float(b["logZ"]), best_rmse=float(b["rmse"])))
    best_df = pd.DataFrame(best_rows).sort_values("seed")
    best_csv = GRID_DIR / f"rpf_grid_sweep_{key}_best_per_seed.csv"
    best_df.to_csv(best_csv, index=False)

    # (ii) seed-averaged logZ(c) curve; non-finite logZ is treated as NaN and excluded
    alld["logZ_f"] = alld["logZ"].where(np.isfinite(alld["logZ"]))
    agg = (alld.groupby(["cfg", "c"], as_index=False)
           .agg(logZ_mean=("logZ_f", "mean"), logZ_std=("logZ_f", "std"),
                n_finite=("logZ_f", "count"), n_seed=("seed", "nunique"),
                rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std")))
    gi = agg["logZ_mean"].idxmax()
    agg["is_mean_grid_best"] = agg.index == gi
    mean_csv = GRID_DIR / f"rpf_grid_sweep_{key}_mean.csv"
    agg.to_csv(mean_csv, index=False)

    sel = best_df.groupby("best_c").size().sort_values(ascending=False)
    mb = agg.loc[gi]
    print(f"\n===== RPF grid sweep summary: {key} ({len(files)} seeds) =====")
    print("grid-best c selection frequency across seeds:")
    for c, cnt in sel.items():
        print(f"  c={c:g}: {cnt}/{len(best_df)} seeds")
    print(f"seed-averaged grid-best = c={mb['c']:g}  "
          f"logZ_mean={mb['logZ_mean']:.2f} ± {mb['logZ_std']:.2f} "
          f"(n_finite={int(mb['n_finite'])}/{int(mb['n_seed'])})  rmse_mean={mb['rmse_mean']:.4f}")
    print(f"[+] Saved: {best_csv}")
    print(f"[+] Saved: {mean_csv}")
