# -*- coding: utf-8 -*-
"""Evaluation at the data-generating noise values, for Appendix B of the paper.

Evaluates the true (sigma_sys, sigma_obs) under exactly the protocol of the
grid ground truth: fidelity N, all T steps and the five seeds of GRID_SEEDS.

Usage:
  python src/estimate/run_dgp_noise.py <rw|l63|l96>   # → Results/dgp_reference_{key}.csv
  python src/estimate/run_dgp_noise.py all            # all three models at once
The table is built by python src/aggregate/make_figures.py, whose
make_table_dgp writes Results/plots/table_dgp.tex.
"""
import argparse

import _paths  # noqa: F401
from system_models import MODELS
from driver_dgp import run_dgp

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="evaluation at the data-generating noise values (for Appendix B)")
    ap.add_argument("key", choices=list(MODELS) + ["all"], help="model (rw/l63/l96/all)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="evaluation seeds (default: settings.GRID_SEEDS, the same as the grid)")
    ap.add_argument("--N", type=int, default=None,
                    help="number of particles for the evaluation (default: GRID_SETTINGS[key]['N'], the same as the grid)")
    args = ap.parse_args()
    keys = list(MODELS) if args.key == "all" else [args.key]
    for k in keys:
        run_dgp(k, seeds=args.seeds, N=args.N)
        print()
