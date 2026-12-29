# -*- coding: utf-8 -*-
"""Proposed method (Zoom+CRN), searching over the RPF bandwidth c, with
sys/obs fixed at their true values.

Usage: python src/estimate/run_proposed_bandwidth.py <rw|l63|l96>
Output: Results/rpf_{key}.png, Results/rpf_{key}_{rounds,summary}.csv
"""
import argparse
import _paths  # noqa: F401
from system_models import MODELS
from driver_rpf import run_rpf

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="proposed method Zoom+CRN (search over the RPF bandwidth c)")
    ap.add_argument("key", choices=list(MODELS), help="model (rw/l63/l96)")
    args = ap.parse_args()
    run_rpf(args.key)
