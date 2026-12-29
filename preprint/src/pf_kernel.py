# -*- coding: utf-8 -*-
"""
Particle-filter kernels (numba njit, one observation step at a time)
====================================================
Design decisions, fixed by measurement (2026-06-25):
  - Parallelism uses prange over the particle axis **once per observation
    step**, fusing the oi forecast substeps and the log-likelihood of one
    particle into a single parallel region. Opening a parallel region at every
    forecast substep costs far more than it saves.
  - The numba thread count is **pinned to the physical cores
    (OMP_NUM_THREADS)**, because this environment misreads the cgroup and
    would otherwise use 48.
  - parallel=True (particle parallelism) is used for the heavy model (L96) and
    the serial version for the cheap ones (RW/L63). L96 gains about 4.7x on 8
    threads, while one step of RW/L63 is light enough that serial is faster.
  - prange only writes independently per particle and performs no parallel
    reduction; logmeanexp and resampling are sequential. The result is
    therefore **bit-identical** to the serial version and identical across
    runs, so parallel execution is fully reproducible.

Each step kernel processes one observation step and returns (the increment of
logZ, the estimate est(D,)). X is updated in place. The only randomness comes
from the pre-generated xi_obs (oi,n,D) and the scalar u; no random numbers are
drawn inside njit code, which is what keeps the common random numbers
consistent.
"""
import os

import numpy as np
import numba
from numba import njit, prange

# pin the numba thread count to the physical cores, avoiding the 48 misread from the cgroup
_NTHREADS = int(os.environ.get("OMP_NUM_THREADS") or 0) or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
try:
    numba.set_num_threads(_NTHREADS)
except Exception:
    pass

# L96 constants
_L96_F, _L96_DT = 8.0, 0.005
_L96_MASK = np.arange(0, 40, 2, dtype=np.int64)
# L63 constants
_L63_DT, _L63_SIGMA, _L63_RHO, _L63_BETA = 0.01, 10.0, 28.0, 8.0 / 3.0


# =====================================================================
# RW (D=1, serial)
# =====================================================================
@njit(cache=True)
def _step_rw(X, sys, obsstd, obs_t, xi_obs, u, oi):
    n = X.shape[0]
    var = obsstd * obsstd
    cnst = 0.5 * np.log(2.0 * np.pi * var)
    ll = np.empty(n)
    for i in range(n):
        x = X[i, 0]
        for j in range(oi):
            x += xi_obs[j, i, 0] * sys
        X[i, 0] = x
        d = x - obs_t[0]
        ll[i] = -0.5 * d * d / var - cnst
    return _finish_1d(X, ll, u)


# =====================================================================
# L63 (D=3, serial)
# =====================================================================
@njit(cache=True)
def _step_l63(X, sys, obsstd, obs_t, xi_obs, u, oi):
    n = X.shape[0]
    var = obsstd * obsstd
    cnst = 0.5 * 3 * np.log(2.0 * np.pi * var)
    ll = np.empty(n)
    for i in range(n):
        x = X[i, 0]; y = X[i, 1]; z = X[i, 2]
        for j in range(oi):
            dx = _L63_SIGMA * (y - x)
            dy = x * (_L63_RHO - z) - y
            dz = x * y - _L63_BETA * z
            x = x + _L63_DT * dx + xi_obs[j, i, 0] * sys
            y = y + _L63_DT * dy + xi_obs[j, i, 1] * sys
            z = z + _L63_DT * dz + xi_obs[j, i, 2] * sys
        X[i, 0] = x; X[i, 1] = y; X[i, 2] = z
        d0 = x - obs_t[0]; d1 = y - obs_t[1]; d2 = z - obs_t[2]
        ll[i] = -0.5 * (d0 * d0 + d1 * d1 + d2 * d2) / var - cnst
    return _finish_md(X, ll, u)


# =====================================================================
# L96 (D=40, parallel)
# =====================================================================
@njit(parallel=True, cache=True)
def _step_l96(X, sys, obsstd, obs_t, xi_obs, u, oi):
    n = X.shape[0]; D = X.shape[1]
    var = obsstd * obsstd
    Dobs = _L96_MASK.shape[0]
    cnst = 0.5 * Dobs * np.log(2.0 * np.pi * var)
    ll = np.empty(n)
    for i in prange(n):                              # particle parallelism, once per observation step
        tmp = np.empty(D)
        for j in range(oi):
            for d in range(D):
                tmp[d] = X[i, d]
            for d in range(D):
                dp1 = tmp[(d + 1) % D]; dm1 = tmp[(d - 1) % D]; dm2 = tmp[(d - 2) % D]
                X[i, d] = tmp[d] + _L96_DT * ((dp1 - dm2) * dm1 - tmp[d] + _L96_F) + xi_obs[j, i, d] * sys
        d2 = 0.0
        for q in range(Dobs):
            dd = X[i, _L96_MASK[q]] - obs_t[_L96_MASK[q]]
            d2 += dd * dd
        ll[i] = -0.5 * d2 / var - cnst
    return _finish_md(X, ll, u)


# =====================================================================
# Shared finishing step (sequential and deterministic): logmeanexp, the estimate, and sorted/correlated systematic resampling
# =====================================================================
@njit(cache=True)
def _finish_1d(X, ll, u):
    n = X.shape[0]
    m = ll[0]
    for i in range(1, n):
        if ll[i] > m:
            m = ll[i]
    ssum = 0.0
    for i in range(n):
        ssum += np.exp(ll[i] - m)
    logZ_inc = m + np.log(ssum / n)
    est = np.zeros(1)
    for i in range(n):
        est[0] += (np.exp(ll[i] - m) / ssum) * X[i, 0]
    # sorted/correlated systematic resampling, ranked by the value of the first dimension
    order = np.argsort(X[:, 0])
    Xn = np.empty_like(X)
    k = 0
    cum = np.exp(ll[order[0]] - m) / ssum
    for kk in range(n):
        pos = (u + kk) / n
        while cum < pos and k < n - 1:
            k += 1
            cum += np.exp(ll[order[k]] - m) / ssum
        Xn[kk, 0] = X[order[k], 0]
    for i in range(n):
        X[i, 0] = Xn[i, 0]
    if not np.isfinite(logZ_inc):
        logZ_inc = -np.inf
    return logZ_inc, est


@njit(cache=True)
def _finish_md(X, ll, u):
    n = X.shape[0]; D = X.shape[1]
    m = ll[0]
    for i in range(1, n):
        if ll[i] > m:
            m = ll[i]
    ssum = 0.0
    for i in range(n):
        ssum += np.exp(ll[i] - m)
    logZ_inc = m + np.log(ssum / n)
    est = np.zeros(D)
    for i in range(n):
        w = np.exp(ll[i] - m) / ssum
        for d in range(D):
            est[d] += w * X[i, d]
    val = np.empty(n)
    for i in range(n):
        val[i] = X[i, 0]
    order = np.argsort(val)
    Xn = np.empty_like(X)
    k = 0
    cum = np.exp(ll[order[0]] - m) / ssum
    for kk in range(n):
        pos = (u + kk) / n
        while cum < pos and k < n - 1:
            k += 1
            cum += np.exp(ll[order[k]] - m) / ssum
        for d in range(D):
            Xn[kk, d] = X[order[k], d]
    for i in range(n):
        for d in range(D):
            X[i, d] = Xn[i, d]
    if not np.isfinite(logZ_inc):
        logZ_inc = -np.inf
    return logZ_inc, est


# =====================================================================
# dispatch
# =====================================================================
_STEP = {"rw": _step_rw, "l63": _step_l63, "l96": _step_l96}


def step(key, X, sys, obsstd, obs_t, xi_obs, u, oi):
    """Process one observation step.

    Advances X(n,D) and returns (the increment of logZ, est(D,)). The only
    common random numbers are xi_obs and u.
    """
    return _STEP[key](X, float(sys), float(obsstd), obs_t, xi_obs, float(u), int(oi))


def num_threads():
    return _NTHREADS
