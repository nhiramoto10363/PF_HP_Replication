# -*- coding: utf-8 -*-
"""Proposed method (Zoom+CRN), searching over the sys/obs noise.

Usage: python src/estimate/run_proposed_noise.py <rw|l63|l96>
Output: Results/mf_search_{key}.png,
        Results/mf_search_{key}_{rounds,summary}.csv
"""
import argparse
import _paths  # noqa: F401
from system_models import MODELS
from driver_proposed import run_proposed

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="proposed method Zoom+CRN (search over the sys/obs noise)")
    ap.add_argument("key", choices=list(MODELS), help="model (rw/l63/l96)")
    args = ap.parse_args()
    run_proposed(args.key)
