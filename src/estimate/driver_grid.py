# -*- coding: utf-8 -*-
"""Entry logic of the noise (sys/obs) grid-search ground truth (grid-best).

Evaluates the fixed 10x10 grid of search.settings.GRID_SETTINGS separately at
fidelity N. Provides a single-seed run (run_grid) and a multi-seed sweep
(run_grid_sweep); the aggregation lives in the aggregate package.
"""
import time

import _paths  # noqa: F401
import pandas as pd

from system_models import MODELS
import pf_kernel
from crn import save_reference_manifest
from search.settings import GRID_SETTINGS, GRID_SEEDS
from search.zoom import reference, build_configs
from _common import GRID_SEED, RESULTS, GRID_DIR


def _grid_core(key, seed, N, out_csv, manifest_tag):
    """Evaluate the grid for one seed, save it to out_csv and return a dict
    describing grid-best.

    The core shared by run_grid (canonical, single seed) and run_grid_sweep
    (multiple seeds).
    """
    model = MODELS[key]()
    g = GRID_SETTINGS[key]
    configs = build_configs(g["sys_list"], g["obs_list"])
    M = len(configs)
    N = N or g["N"]
    print(f"=== Grid ground truth: {model.name} (M={M}, n=N={N:,}, seed={seed}, "
          f"numba_threads={pf_kernel.num_threads()}) ===")
    save_reference_manifest(model, key, N, M, seed, tag=manifest_tag)
    t0 = time.perf_counter()
    ref = reference(model, key, configs, N, seed)
    print(f"  reference wall={time.perf_counter()-t0:.1f}s, cost={int(ref['_cost'].sum()):,}")
    gb = int(ref.loc[ref["logZ"].idxmax(), "cfg"])
    print(f"\ngrid-best (logZ) = cfg#{gb}: (sys={configs[gb][0]:g}, obs={configs[gb][1]:g})  "
          f"logZ={ref.loc[ref.cfg == gb, 'logZ'].iloc[0]:.2f}")
    print(ref.sort_values("logZ", ascending=False)
          .head(8)[["cfg", "sys", "obs", "logZ", "rmse"]].to_string(index=False))
    if ref["rmse"].notna().any():
        rb = int(ref.loc[ref["rmse"].idxmin(), "cfg"])
        print(f"grid-best (RMSE) = cfg#{rb}: (sys={configs[rb][0]:g}, obs={configs[rb][1]:g}); "
              f"logZ-best vs RMSE-best {'agree' if rb == gb else 'disagree'}")
    ref = ref.drop(columns=["_cost"])
    ref["seed"] = int(seed)
    ref["is_grid_best"] = ref["cfg"] == gb
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(out_csv, index=False)
    print(f"\n[+] Saved: {out_csv}")
    gbr = ref.loc[ref.cfg == gb].iloc[0]
    return dict(seed=int(seed), best_sys=float(gbr["sys"]), best_obs=float(gbr["obs"]),
                best_logZ=float(gbr["logZ"]), best_rmse=float(gbr["rmse"]))


def run_grid(key, seed=GRID_SEED, N=None, tag=""):
    """Canonical single-seed grid ground truth.

    Saved directly under Results/, where the figures and tables read it.
    """
    _grid_core(key, seed, N, RESULTS / f"grid_reference_{key}{tag}.csv", manifest_tag="_grid")


def run_grid_sweep(key, seeds=None, N=None):
    """Evaluate the grid under several seeds, writing one file per seed to
    Results/grid_search/grid_reference_{key}_seed{seed}.csv.

    This is how the instability of the L96 grid-best is measured and averaged
    out. Call aggregate.grid_aggregate.aggregate_grid_sweep separately to
    aggregate them.
    """
    seeds = list(GRID_SEEDS if seeds is None else seeds)
    print(f"########## grid sweep: {key} over seeds {seeds} ##########")
    bests = []
    for seed in seeds:
        out_csv = GRID_DIR / f"grid_reference_{key}_seed{seed}.csv"
        bests.append(_grid_core(key, seed, N, out_csv, manifest_tag=f"_grid_seed{seed}"))
        print()
    return bests
