# -*- coding: utf-8 -*-
"""Grid-search ground truth over the RPF bandwidth c (a 1D grid, grid-best),
with sys/obs fixed at their true values.

Usage:
  python src/estimate/run_grid_bandwidth.py <rw|l63|l96>          # single seed -> Results/rpf_grid_{key}.csv
  python src/estimate/run_grid_bandwidth.py <rw|l63|l96> --sweep  # several seeds -> Results/grid_search/ plus aggregation
"""
import argparse
import _paths  # noqa: F401
from system_models import MODELS
from driver_rpf import run_rpf_grid, run_rpf_grid_sweep

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="grid-search ground truth over the RPF bandwidth c")
    ap.add_argument("key", choices=list(MODELS), help="model (rw/l63/l96)")
    ap.add_argument("--sweep", action="store_true", help="run the multi-seed sweep and aggregate it")
    args = ap.parse_args()
    if args.sweep:
        run_rpf_grid_sweep(args.key)
        from aggregate.grid_aggregate import aggregate_rpf_grid_sweep
        aggregate_rpf_grid_sweep(args.key)
    else:
        run_rpf_grid(args.key)
