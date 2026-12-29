# -*- coding: utf-8 -*-
"""Evaluation at the data-generating noise values, for Appendix B of the paper.

Reads the true (sigma_sys, sigma_obs) from Data/<model>/metadata.json and
evaluates them under **exactly the protocol** of the grid ground truth:
fidelity N, all T steps, config-independent common random numbers and the same
seed set GRID_SEEDS. Writes Results/dgp_reference_{key}.csv, one row per seed.
The aggregation and the table are built by plots.tables.make_table_dgp.

On the config index: the CRN of the reference depends on the config index ci
through seed+7*(ci+1). For the models whose data-generating values fall on a
grid point (rw: (0.15,0.2), l63: (0.3,1.0)) the same ci as in the grid is
assigned, so logZ and RMSE match the corresponding row of
grid_reference_{key}_seed{seed}.csv exactly. This keeps one configuration from
carrying two different numbers in the paper. On l96 the true obs=1.5 is not a
grid point, so a ci that cannot collide with the grid is assigned, namely the
number of grid points.
"""
import time

import _paths  # noqa: F401
import numpy as np
import pandas as pd

from system_models import MODELS
import pf_kernel
from PF import load_true_noise
from crn import save_reference_manifest
from search.settings import GRID_SETTINGS, GRID_SEEDS
from search.zoom import reference, build_configs
from _common import RESULTS


def dgp_cfg_id(key, sys_t, obs_t, atol=1e-6):
    """Return the config index to assign to the data-generating configuration,
    and whether it falls on a grid point.

    If it matches a grid point, that index is used, which makes the CRN
    identical to the grid; otherwise the number of grid points is used, which
    cannot collide.
    """
    g = GRID_SETTINGS[key]
    cfgs = build_configs(g["sys_list"], g["obs_list"])
    for ci, (s, o) in enumerate(cfgs):
        if abs(s - sys_t) <= atol and abs(o - obs_t) <= atol:
            return ci, True
    return len(cfgs), False


def run_dgp(key, seeds=None, N=None):
    """Evaluate the single data-generating noise configuration at fidelity N
    under each seed of GRID_SEEDS and save one row per seed to
    Results/dgp_reference_{key}.csv.

    Returns the saved DataFrame.
    """
    model = MODELS[key]()
    g = GRID_SETTINGS[key]
    N = int(N or g["N"])
    seeds = list(GRID_SEEDS if seeds is None else seeds)
    sys_t, obs_t = load_true_noise(model)
    ci, on_grid = dgp_cfg_id(key, sys_t, obs_t)

    print(f"=== DGP evaluation: {model.name} (sys={sys_t:g}, obs={obs_t:g}, n=N={N:,}, "
          f"seeds={seeds}, cfg#{ci}{' = grid point' if on_grid else ' (not a grid point)'}, "
          f"numba_threads={pf_kernel.num_threads()}) ===")

    rows = []
    for seed in seeds:
        save_reference_manifest(model, key, N, 1, seed, tag=f"_dgp_seed{seed}")
        t0 = time.perf_counter()
        ref = reference(model, key, [(sys_t, obs_t)], N, seed, cfg_ids=[ci])
        r = ref.iloc[0]
        rows.append(dict(cfg=int(r["cfg"]), sys=float(r["sys"]), obs=float(r["obs"]),
                         logZ=float(r["logZ"]), rmse=float(r["rmse"]),
                         seed=int(seed), N=N, on_grid=bool(on_grid)))
        print(f"  seed={seed}: logZ={r['logZ']:.2f}  rmse={r['rmse']:.4f}  "
              f"(wall={time.perf_counter() - t0:.1f}s)")

    df = pd.DataFrame(rows)
    out = RESULTS / f"dgp_reference_{key}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    lz = df["logZ"].where(np.isfinite(df["logZ"]))
    print(f"\nDGP (sys={sys_t:g}, obs={obs_t:g}): logZ = {lz.mean():.2f} +/- "
          f"{lz.std():.2f} ({int(lz.notna().sum())}/{len(df)} finite seeds), "
          f"RMSE = {df['rmse'].mean():.4f} +/- {df['rmse'].std():.4f}")
    print(f"[+] Saved: {out}")
    return df
