# -*- coding: utf-8 -*-
"""Sensitivity to the shrink factor gamma and the expansion factor psi, for
the proposed method searching over the sys/obs noise.

Usage: python src/estimate/run_sensitivity_noise.py <rw|l63|l96>
Output: Results/sensitivity/sens_zoom_{key}{,_agg}.csv, sens_zoom_{key}.png
"""
import argparse
import _paths  # noqa: F401
from system_models import MODELS
from driver_sensitivity import run_sensitivity

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="gamma/psi sensitivity analysis (zoom, search over sys/obs)")
    ap.add_argument("key", choices=list(MODELS), help="model (rw/l63/l96)")
    args = ap.parse_args()
    run_sensitivity(args.key)
