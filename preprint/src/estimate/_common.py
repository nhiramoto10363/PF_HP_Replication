# -*- coding: utf-8 -*-
"""Constants shared by the estimate scripts: the canonical seeds and the
output paths. Shared by the driver_*.py modules.
"""
import _paths  # noqa: F401  (puts src/ on sys.path)
from system_models import ROOT

SEED = 1        # canonical seed of the proposed zoom and RPF searches
GRID_SEED = 0   # seed of the grid ground truth
RESULTS = ROOT / "Results"
GRID_DIR = RESULTS / "grid_search"   # output directory of the grid-search sweep
SENS_DIR = RESULTS / "sensitivity"   # output directory of the gamma/psi sensitivity analysis
