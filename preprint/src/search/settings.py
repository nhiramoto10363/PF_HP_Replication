# -*- coding: utf-8 -*-
"""
Canonical settings (single source of truth for reproducibility)
===============================================================
Collects the **canonical settings** that produce the figures and tables of the
paper, for the three models (rw / l63 / l96). The `estimate/run_*.py` entry
points read this module, so they run without arguments and reproduce a unique
result.

  - ZOOM_SETTINGS : proposed method (Zoom+CRN). center/width/bounds give the
                    initial search region R_0 and the global bounds.
  - GRID_SETTINGS : fixed grid and evaluation fidelity N for the exhaustive
                    grid-search ground truth (grid-best).
  - Fixed hyperparameters : eta (keep fraction) and gamma (shrink factor) of
                    the proposed method.
"""
import numpy as np


def _grid(lo, hi, n=10):
    """n equally spaced points on [lo, hi] (for the unified 10x10 grid).

    Returns a list of floats.
    """
    return np.round(np.linspace(lo, hi, n), 6).tolist()

# --- Fixed hyperparameters of the proposed method (shared by all models) ---
ETA_KEEP = 0.5     # keep fraction eta in (0,1) of the inner SH (top eta survive)
GAMMA = 0.5        # zoom shrink factor gamma (on improvement, <1 zooms in) - fixed at 0.5 for a fair comparison
EXPAND = 1.2       # zoom expansion factor psi (on stagnation, >1) - fixed at 1.2 for a fair comparison
ROUNDS = 10        # number of outer rounds K - fixed at 10 for every method

# 2026-07-22: the true system noise of the data generation was adjusted and the
#   search regions were redesigned, so that all methods are compared fairly.
#   True sys: RW 0.05->0.15 (slightly below obs=0.2), L63/L96 0.25->0.3.
#   Search region (= grid domain = ZOOM bounds): 10x10, 10 equally spaced
#   points on each of the sys/obs axes.
#     RW  : sys,obs in [0.05, 0.50]
#     L63 : sys in [0.1, 1.0], obs in [0.5, 1.4] (places the true sys=0.3 and
#           obs=1.0 on grid points. step=0.1 aligns both axes, and obs=1.0 sits
#           near the middle at index 5. The old [0.5,1.5] missed 1.0 with 10
#           equally spaced points. 2026-07-23)
#     L96 : sys in [0.1, 1.0], obs in [1.0, 3.5] (true obs=1.5. The logZ-optimal
#           obs exceeded 2 and stuck to the boundary, so the range was extended
#           upwards to contain the optimum. 2026-07-22)
#   Rounds 10 / shrink gamma=0.5 / expansion psi=1.2 throughout. The initial
#   ZOOM region R_0 is the whole grid domain (center = region center, width =
#   region width), so the proposed method and the grid ground truth are
#   compared over the same region and at the same N.

# --- Canonical settings of the proposed method (Zoom+CRN) ---
ZOOM_SETTINGS = {
    "rw":  dict(M=16, N=2048, rounds=ROUNDS, sampling="lhs", expand=EXPAND,
                center=(0.275, 0.275), width=(0.45, 0.45),
                bounds=((0.05, 0.50), (0.05, 0.50)), r=128),
    "l63": dict(M=16, N=5000, rounds=ROUNDS, sampling="lhs", expand=EXPAND,
                center=(0.55, 0.95), width=(0.9, 0.9),
                bounds=((0.1, 1.0), (0.5, 1.4)), r=64),
    "l96": dict(M=9,  N=9000, rounds=ROUNDS, sampling="lhs", expand=EXPAND,
                center=(0.55, 2.25), width=(0.9, 2.5),
                bounds=((0.1, 1.0), (1.0, 3.5)), r=1000),
}


# --- Fixed grid and evaluation fidelity N of the grid-search ground truth ---
# N matches the reference particle count of the proposed method
# (ZOOM_SETTINGS), so that grid-best and proposed are compared at the same N.
# 2026-07-22: unified to 10x10=100 configs for every model. Each of the
# sys/obs axes uses 10 equally spaced points over the same range as the ZOOM
# search region (bounds). The true values (RW (0.15,0.2) / L63 (0.3,1.0) /
# L96 (0.3,1.5)) lie inside.
GRID_SETTINGS = {
    "rw":  dict(sys_list=_grid(0.05, 0.50),
                obs_list=_grid(0.05, 0.50),
                N=2048),                                    # 100 configs, N = ZOOM_SETTINGS["rw"]["N"]
    "l63": dict(sys_list=_grid(0.1, 1.0),
                obs_list=_grid(0.5, 1.4),
                N=5000),                                    # 100 configs, N = ZOOM_SETTINGS["l63"]["N"]
    "l96": dict(sys_list=_grid(0.1, 1.0),
                obs_list=_grid(1.0, 3.5),
                N=9000),                                    # 100 configs, N = ZOOM_SETTINGS["l96"]["N"]
}


# --- Seeds for the grid-search sweep ---
# On L96 the Monte Carlo reference evaluation is seed dependent and grid-best
# fluctuates (high dimension, weight degeneracy). The grid is therefore
# evaluated under several seeds, written per seed to Results/grid_search/ and
# aggregated into a stable ground truth.
GRID_SEEDS = [0, 1, 2, 3, 4]


# =====================================================================
# RPF bandwidth experiment (system/observation noise fixed at the
# data-generating values; only the bandwidth multiplier c is estimated, in 1D)
# =====================================================================
# The true sys/obs are read from Data/<model>/metadata.json (PF.load_true_noise).
# c is the multiplier in h = c*h_opt(n,d), where c=1 is the theoretical optimum
# of the Epanechnikov rule of thumb. center/width/bounds give the 1D search
# region.
RPF_SETTINGS = {
    "rw":  dict(M=16, N=2048, rounds=ROUNDS, sampling="lhs", expand=EXPAND,
                center=1.0, width=2.0, bounds=(0.01, 5.0)),
    "l63": dict(M=16, N=5000, rounds=ROUNDS, sampling="lhs", expand=EXPAND,
                center=1.0, width=2.0, bounds=(0.01, 8.0)),
    "l96": dict(M=9,  N=9000, rounds=ROUNDS, sampling="lhs", expand=EXPAND,
                center=1.0, width=2.0, bounds=(0.01, 8.0)),
}

# RPF grid ground truth (1D grid over c and evaluation fidelity N). c=0 means
# no regularization, that is, the standard particle filter.
RPF_GRID_SETTINGS = {
    "rw":  dict(c_list=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], N=2048),
    "l63": dict(c_list=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], N=5000),
    "l96": dict(c_list=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], N=9000),
}


# =====================================================================
# Sensitivity to the shrink factor gamma and the expansion factor psi
# (robustness of the zoom refinement hyperparameters)
# =====================================================================
# The outer zoom of the proposed method updates the region width by
# "w *= gamma on improvement (<1 shrinks, that is, zooms in) / w *= psi on
# stagnation (>1 expands)" in refine_region. Sweeping gamma and psi over a grid
# checks that the estimate (the incumbent sys/obs, or c for the RPF) and the
# reference logZ/RMSE at n=N **converge stably to the same good region**, that
# is, that the result is insensitive to how gamma and psi are chosen.
#
# Efficiency: the search CRN (initial cloud, forecast noise, resampling offset)
# depends only on (N,M,R,n_ck,seed) and is invariant to gamma and psi. Building
# the CRN once per seed therefore lets the whole gamma x psi grid reuse it.
SENS_GAMMAS = [0.3, 0.5, 0.7]      # shrink factor gamma in (0,1) (on improvement; smaller zooms in faster)
SENS_EXPANDS = [1.5, 2.0, 3.0]     # expansion factor psi > 1 (on stagnation; larger re-searches more widely)
SENS_SEEDS = [1, 2, 3]             # seeds for Monte Carlo stability (robustness judged by seed mean +/- std)
