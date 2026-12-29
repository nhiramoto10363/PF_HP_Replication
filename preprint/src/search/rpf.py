# -*- coding: utf-8 -*-
"""
RPF bandwidth tuning (1D zoom search)
==================================================
The RPF experiment: the proposed zoom search (search/zoom.py) applied to a
**one-dimensional search over the bandwidth multiplier c**. The system and
observation noise are fixed at the data-generating values
(PF.load_true_noise), and **only c** is estimated by maximizing logZ.

  - rpf_inner_sh    : inner screening over c (particle count = fidelity,
                      time-outer, shared CRN, discard and reallocate)
  - rpf_zoom_search : outer 1D refinement (centered on the incumbent; shrink
                      by gamma on improvement, expand by psi on stagnation)
  - rpf_reference   : grid ground truth (each c evaluated separately at
                      fidelity N, with config-independent CRN)

The evaluation kernel is rpf_kernel.step_rpf, which applies the Epanechnikov
regularization after resampling with h = c*h_opt(n,D).
"""
import numpy as np
import pandas as pd

from PF import load_data
import rpf_kernel
from rpf_kernel import epanechnikov_hopt
from crn import RpfSearchRound, RpfReferenceConfig, segment_bounds, _round_seed
from search.settings import ETA_KEEP

WIDTH_FLOOR = 1e-4


# =====================================================================
# Helpers for the 1D search region
# =====================================================================
def _box_1d(center, width, bounds):
    return max(bounds[0], center - width / 2), min(bounds[1], center + width / 2)


def _sample_1d(center, width, M, sampling, rng, bounds):
    lo, hi = _box_1d(center, width, bounds)
    span = hi - lo
    if sampling == "grid":
        return [float(x) for x in np.linspace(lo, hi, M)]
    if sampling == "lhs":
        u = (np.arange(M) + rng.random(M)) / M
        rng.shuffle(u)
        return [float(lo + ui * span) for ui in u]
    if sampling == "random":
        return [float(lo + ui * span) for ui in rng.random(M)]
    raise ValueError(f"unknown sampling: {sampling}")


def _init_center(obs):
    c0 = float(np.nanmean(obs[:, 0]))
    return 0.0 if not np.isfinite(c0) else c0


# =====================================================================
# Inner screening over c in 1D (time-outer, shared CRN, discard and reallocate)
# =====================================================================
def rpf_inner_sh(model, key, c_configs, N, eta, n_ck, crn_round, sys_t, obs_t, verbose=False):
    obs, _ = load_data(model)
    T, oi, D = len(obs), model.obs_interval, model.dim
    M = len(c_configs)
    c_all = np.array(c_configs, dtype=np.float64)

    n0 = max(1, N // M)
    active = list(range(M))
    Xof = {m: np.array(crn_round.x0[:n0], dtype=np.float64) for m in active}
    logZ = np.zeros(M)
    segs = segment_bounds(T, n_ck)
    cost = 0

    for si, (t0, t1) in enumerate(segs):
        n = Xof[active[0]].shape[0]
        h_opt_n = epanechnikov_hopt(n, D)             # h = c*h_opt(n,D); n is constant within a segment
        for t in range(t0, t1):                       # time-outer
            xi_obs, u_off, u_base = crn_round.step(t, n)
            for m in active:                          # sequential over the configs (values of c)
                h = c_all[m] * h_opt_n
                dlz, _ = rpf_kernel.step_rpf(key, Xof[m], sys_t, obs_t, h, obs[t],
                                             xi_obs, u_off, u_base, oi)
                logZ[m] += dlz
        cost += len(active) * n * (t1 - t0)

        if si < len(segs) - 1 and len(active) > 1:    # discard and reallocate
            B = len(active)
            keep = max(1, int(np.ceil(eta * B)))
            order = sorted(active, key=lambda m: logZ[m], reverse=True)[:keep]
            n_new = max(n, N // keep)
            tile = np.arange(n_new) % n
            active = order
            for m in active:
                Xof[m] = Xof[m][tile].copy()
            if verbose:
                print(f"  [t={t1:5d}] keep {keep:3d} (n={n_new})  top c={c_all[active[0]]:.4g} "
                      f"logZ={logZ[active[0]]:.1f}")

    win = max(active, key=lambda m: logZ[m])
    return dict(winner_c=float(c_all[win]), winner_logZ=float(logZ[win]),
                logZ_all=logZ, survivors=[int(a) for a in active], cost=cost)


# =====================================================================
# Outer 1D zoom (refine around the incumbent c)
# =====================================================================
def rpf_zoom_search(model, key, center0, width0, M, N, eta, n_ck, R, gamma, sampling,
                    bounds, sys_t, obs_t, seed=1, verbose=True, expand=1.0):
    obs, _ = load_data(model)
    c0, D = _init_center(obs), model.dim
    n0 = max(1, N // M)
    center, width = center0, width0
    inc_c, inc_logZ = None, -np.inf
    history = []
    for r in range(R):
        smp_rng = np.random.default_rng(seed + 100 * (r + 1))
        c_configs = _sample_1d(center, width, M, sampling, smp_rng, bounds)
        crn_round = RpfSearchRound(_round_seed(seed, r), n0, c0, model.obs_interval, D)
        mf = rpf_inner_sh(model, key, c_configs, N, eta, n_ck, crn_round, sys_t, obs_t)

        win_c, win_logZ = mf["winner_c"], mf["winner_logZ"]
        improved = (inc_c is None) or (win_logZ > inc_logZ)
        if improved:
            inc_c, inc_logZ = win_c, win_logZ
        lo, hi = _box_1d(center, width, bounds)
        history.append(dict(round=r, box=(lo, hi), c_configs=c_configs, logZ_all=mf["logZ_all"],
                            winner=win_c, winner_logZ=win_logZ, improved=improved,
                            inc_c=inc_c, cost=mf["cost"]))
        if verbose:
            flag = "+" if improved else "·"
            print(f"[round {r+1}/{R}] c[{lo:.4g},{hi:.4g}]  winner c={win_c:.4g} "
                  f"logZ={win_logZ:.2f} [{flag}] | incumbent c={inc_c:.4g} logZ={inc_logZ:.2f}")
        center = float(np.clip(inc_c, bounds[0], bounds[1]))
        width = max(WIDTH_FLOOR, width * (gamma if improved else expand))

    return dict(inc_c=inc_c, inc_logZ=inc_logZ, history=history,
                M=M, N=N, R=R, gamma=gamma, sampling=sampling, expand=expand)


# =====================================================================
# Reference: grid ground truth over c, with independent CRN per config
# =====================================================================
def rpf_reference(model, key, c_list, n_eval, sys_t, obs_t, seed, verbose=False):
    obs, truth = load_data(model)
    T, oi, D = len(obs), model.obs_interval, model.dim
    c0 = _init_center(obs)
    h_opt = epanechnikov_hopt(n_eval, D)
    rows = []
    for ci, c in enumerate(c_list):
        rc = RpfReferenceConfig(ci, n_eval, c0, seed, oi, D)
        X = np.array(rc.x0[:n_eval], dtype=np.float64)
        h = float(c) * h_opt
        logZ = 0.0
        ests = np.empty((T, D))
        for t in range(T):
            xi_obs, u_off, u_base = rc.step(t, n_eval)
            dlz, est = rpf_kernel.step_rpf(key, X, sys_t, obs_t, h, obs[t],
                                           xi_obs, u_off, u_base, oi)
            logZ += dlz
            ests[t] = est
        rmse = np.nan
        if truth is not None:
            e = (ests - truth)[model.burn_in:]
            rmse = float(np.sqrt(np.mean(e ** 2)))
        rows.append(dict(cfg=ci, c=float(c), logZ=float(logZ), rmse=rmse))
        if verbose:
            print(f"  ref c={c:g} (h={h:.4g}) logZ={logZ:.2f} rmse={rmse}")
    df = pd.DataFrame(rows)
    df["_cost"] = n_eval * T
    return df
