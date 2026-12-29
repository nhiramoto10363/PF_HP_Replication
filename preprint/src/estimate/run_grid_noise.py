# -*- coding: utf-8 -*-
"""Grid-search ground truth over the sys/obs noise (10x10, grid-best).

Usage:
  python src/estimate/run_grid_noise.py <rw|l63|l96>            # single seed -> Results/grid_reference_{key}.csv
  python src/estimate/run_grid_noise.py <rw|l63|l96> --sweep    # several seeds -> Results/grid_search/ plus aggregation
"""
import argparse
import _paths  # noqa: F401
from system_models import MODELS
from driver_grid import run_grid, run_grid_sweep

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="grid-search ground truth over the sys/obs noise")
    ap.add_argument("key", choices=list(MODELS), help="model (rw/l63/l96)")
    ap.add_argument("--sweep", action="store_true", help="run the multi-seed sweep and aggregate it")
    args = ap.parse_args()
    if args.sweep:
        run_grid_sweep(args.key)
        from aggregate.grid_aggregate import aggregate_grid_sweep
        aggregate_grid_sweep(args.key)
    else:
        run_grid(args.key)
