# -*- coding: utf-8 -*-
"""
PRS search with region refinement (zoom) - core implementation
==============================================================
The single implementation of Algorithm 1 of the paper. Design decisions, fixed
by measurement:

  - Parallelism is concentrated in pf_kernel (prange over particles within one
    observation step; parallel on L96 only, serial on RW and L63). The config
    axis, the rounds and the seeds are sequential (no joblib).
  - The inner screening loop is **time-outer**: at each t the shared CRN is
    drawn once and the active configurations are looped over. Even on L96 this
    holds only one step of noise, (oi,n,D), at a time, so memory does not blow
    up.
  - The CRN comes from crn.py (materialized = array file, or streamed = seed
    plus ThreadedNormal32 regenerated per segment in parallel).

Contents:
  - inner_sh        : inner Algorithm 1 (screening, lockstep CRN, discard and
                      reallocate)
  - zoom_search     : outer refinement (centered on the incumbent; shrink by
                      gamma on improvement, expand by psi on stagnation)
  - reference       : grid ground truth (every config evaluated separately at
                      fidelity N, with config-independent CRN)
  - region helpers  : region_box / sample_region / refine_region /
                      default_checkpoints / build_configs
"""
import numpy as np
import pandas as pd

from PF import load_data
import pf_kernel
from crn import SearchRound, ReferenceConfig, segment_bounds, load_search_round
from search.settings import ETA_KEEP, GAMMA


# =====================================================================
# Helpers for the search region R=(center,width); center and width are
# two-dimensional, over (sys,obs)
# =====================================================================
WIDTH_FLOOR = 1e-4   # lower bound that keeps the width from collapsing to a single point


def region_box(region, bounds):
    """Turn region=((cs,co),(ws,wo)) into the rectangle (lo, hi) clipped to bounds."""
    (cs, co), (ws, wo) = region
    (bs, bo) = bounds
    lo = [max(bs[0], cs - ws / 2), max(bo[0], co - wo / 2)]
    hi = [min(bs[1], cs + ws / 2), min(bo[1], co + wo / 2)]
    return np.array(lo), np.array(hi)


def _lhs(rng, M, d):
    """Latin hypercube sample (M,d) in [0,1): stratify each column, then shuffle."""
    u = (np.arange(M)[:, None] + rng.random((M, d))) / M
    for j in range(d):
        rng.shuffle(u[:, j])
    return u


def sample_region(region, M, sampling, rng, bounds):
    """Draw the configurations [(sys,obs), ...] from R_r.

    For sampling="grid" the count is rounded to about sqrt(M) x sqrt(M).
    """
    lo, hi = region_box(region, bounds)
    span = hi - lo
    if sampling == "grid":
        g = max(2, int(round(np.sqrt(M))))
        sv = np.linspace(lo[0], hi[0], g)
        ov = np.linspace(lo[1], hi[1], g)
        pts = [(float(s), float(o)) for s in sv for o in ov]
    elif sampling == "lhs":
        u = _lhs(rng, M, 2)
        pts = [(float(lo[0] + u[i, 0] * span[0]),
                float(lo[1] + u[i, 1] * span[1])) for i in range(M)]
    elif sampling == "random":
        u = rng.random((M, 2))
        pts = [(float(lo[0] + u[i, 0] * span[0]),
                float(lo[1] + u[i, 1] * span[1])) for i in range(M)]
    else:
        raise ValueError(f"unknown sampling: {sampling}")
    return pts


def refine_region(region, incumbent_phi, gamma, bounds, improved, expand):
    """Recenter on the incumbent and rescale the width.

    The width is multiplied by gamma on improvement and by expand (= psi) on
    stagnation, then clipped to bounds.
    """
    (_, _), (ws, wo) = region
    (bs, bo) = bounds
    nc = (float(np.clip(incumbent_phi[0], bs[0], bs[1])),
          float(np.clip(incumbent_phi[1], bo[0], bo[1])))
    factor = gamma if improved else expand
    nw = (max(WIDTH_FLOOR, ws * factor), max(WIDTH_FLOOR, wo * factor))
    return (nc, nw)


def default_checkpoints(M, eta=ETA_KEEP):
    """Default number of screening times n_ck for M candidates and keep rate eta.

    Chosen so that the schedule reaches the top rung.
    """
    return int(np.ceil(np.log(M) / np.log(1 / eta)))


def build_configs(sys_list, obs_list):
    """Expand the product sys_list x obs_list into [(sys, obs), ...].

    Used for the grid ground truth.
    """
    return [(float(s), float(o)) for s in sys_list for o in obs_list]


# =====================================================================
# Inner Algorithm 1 (screening, time-outer, shared CRN, discard and reallocate)
# =====================================================================
def inner_sh(model, key, configs, N, eta, n_ck, crn_round, verbose=False):
    obs, _ = load_data(model)
    T, oi = len(obs), model.obs_interval
    M = len(configs)
    sys_all = np.array([c[0] for c in configs], dtype=np.float64)
    obs_all = np.array([c[1] for c in configs], dtype=np.float64)

    n0 = max(1, N // M)
    active = list(range(M))
    Xof = {m: np.array(crn_round.x0[:n0], dtype=np.float64) for m in active}  # shared initial cloud
    logZ = np.zeros(M)
    segs = segment_bounds(T, n_ck)
    cost = 0

    for si, (t0, t1) in enumerate(segs):
        n = Xof[active[0]].shape[0]
        for t in range(t0, t1):                       # time-outer
            xi_obs, u = crn_round.step(t, n)          # draw the shared noise once per t
            for m in active:                          # sequential over configs (particles run in parallel inside the kernel)
                dlz, _ = pf_kernel.step(key, Xof[m], sys_all[m], obs_all[m],
                                        obs[t], xi_obs, u, oi)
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
                Xof[m] = Xof[m][tile].copy()          # reallocation by deterministic duplication
            if verbose:
                print(f"  [t={t1:5d}] keep {keep:3d} (n={n_new})  "
                      f"top cfg#{active[0]} logZ={logZ[active[0]]:.1f}")

    win = max(active, key=lambda m: logZ[m])
    return dict(winner_cfg=int(win), winner_sys=float(sys_all[win]),
                winner_obs=float(obs_all[win]), winner_logZ=float(logZ[win]),
                logZ_all=logZ, survivors=[int(a) for a in active], cost=cost)


# =====================================================================
# Outer zoom refinement (rounds run sequentially; the incumbent is a running max)
# =====================================================================
def zoom_search(model, key, region0, M, N, eta, n_ck, R, gamma, sampling,
                bounds, seed=1, verbose=True, expand=1.0):
    region = region0
    inc_phi, inc_logZ = None, -np.inf
    history = []
    for r in range(R):
        smp_rng = np.random.default_rng(seed + 100 * (r + 1))
        configs = sample_region(region, M, sampling, smp_rng, bounds)
        crn_round = load_search_round(model, r)       # supplied from the file or the seed
        mf = inner_sh(model, key, configs, N, eta, n_ck, crn_round, verbose=False)

        win_phi = (mf["winner_sys"], mf["winner_obs"])
        win_logZ = mf["winner_logZ"]
        improved = (inc_phi is None) or (win_logZ > inc_logZ)
        if improved:
            inc_logZ, inc_phi = win_logZ, win_phi

        lo, hi = region_box(region, bounds)
        history.append(dict(round=r, region=region, box=(lo, hi), configs=configs,
                            logZ_all=mf["logZ_all"], winner=win_phi, winner_logZ=win_logZ,
                            improved=improved, inc_phi=inc_phi,
                            survivors=mf["survivors"], cost=mf["cost"]))
        if verbose:
            flag = "+" if improved else "·"
            print(f"[round {r+1}/{R}] box sys[{lo[0]:.4g},{hi[0]:.4g}] "
                  f"obs[{lo[1]:.4g},{hi[1]:.4g}]  Mr={len(configs)}  "
                  f"winner=(sys={win_phi[0]:.4g}, obs={win_phi[1]:.4g}) logZ={win_logZ:.2f} "
                  f"[{flag}] | incumbent logZ={inc_logZ:.2f} "
                  f"@(sys={inc_phi[0]:.4g}, obs={inc_phi[1]:.4g})")

        region = refine_region(region, inc_phi, gamma, bounds, improved=improved, expand=expand)

    return dict(inc_phi=inc_phi, inc_logZ=inc_logZ, history=history,
                M=M, N=N, R=R, gamma=gamma, eta=eta, sampling=sampling, expand=expand)


# =====================================================================
# Reference (grid ground truth; config-outer, with independent CRN per config)
# =====================================================================
def reference(model, key, configs, n_eval, seed, verbose=False, cfg_ids=None):
    """Evaluate each configuration honestly at n_eval particles.

    cfg_ids names the configuration indices explicitly (0..len(configs)-1 by
    default). The CRN of ReferenceConfig depends on ci through seed+7*(ci+1),
    so passing the same ci as in the grid reproduces the same random stream,
    and hence the same numbers, when only part of the grid is re-evaluated on
    its own. driver_dgp relies on this.
    """
    obs, truth = load_data(model)
    T, oi, D = len(obs), model.obs_interval, model.dim
    ids = list(range(len(configs))) if cfg_ids is None else list(cfg_ids)
    rows = []
    for ci, (sv, ov) in zip(ids, configs):
        rc = ReferenceConfig(model, ci, n_eval, seed)
        X = np.array(rc.x0[:n_eval], dtype=np.float64)
        logZ = 0.0
        ests = np.empty((T, D))
        for t in range(T):
            xi_obs, u = rc.step(t, n_eval)
            dlz, est = pf_kernel.step(key, X, sv, ov, obs[t], xi_obs, u, oi)
            logZ += dlz
            ests[t] = est
        rmse = np.nan
        if truth is not None:
            e = (ests - truth)[model.burn_in:]
            rmse = float(np.sqrt(np.mean(e ** 2)))
        rows.append(dict(cfg=ci, sys=float(sv), obs=float(ov), logZ=float(logZ), rmse=rmse))
        if verbose:
            print(f"  ref cfg#{ci} (sys={sv:g},obs={ov:g}) logZ={logZ:.2f} rmse={rmse}")
    df = pd.DataFrame(rows)
    df["_cost"] = n_eval * T
    return df
