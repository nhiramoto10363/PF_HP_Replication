# -*- coding: utf-8 -*-
"""
Regularized particle filter (RPF) kernels (numba njit)
===========================================================
For the bandwidth-tuning experiment. Adds **Epanechnikov kernel
regularization after resampling** to the standard particle filter
(pf_kernel). The system and observation noise are fixed at the
data-generating values and **only the bandwidth multiplier c** is tuned.

RPF (Musso, Oudjane and Le Gland, 2001): after systematic resampling the
particles are re-dispersed as
  xbar = xtilde + h * Sigma^{1/2} * u
where Sigma is the empirical covariance of the particle cloud, u is an
Epanechnikov basis sample and h = c*h_opt(n,d). This counteracts sample
impoverishment. On L63 and L96 the true sys is small, so the regularization
becomes the main source of diversity.

Parallelism follows pf_kernel: the forecast and the log-likelihood use prange
over particles once per observation step (on L96 only), while logmeanexp,
resampling and the regularization are sequential and deterministic. Besides
the forecast noise and the offset, the **regularization basis u_base (n,D) is
also shared by every c-configuration**; crn.RpfSearchRound and
RpfReferenceConfig supply it.
"""
import math
import os

import numpy as np
import numba
from numba import njit, prange

_NTHREADS = int(os.environ.get("OMP_NUM_THREADS") or 0) or (
    len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
try:
    numba.set_num_threads(_NTHREADS)
except Exception:
    pass

_JITTER = 1e-9
_L96_F, _L96_DT = 8.0, 0.005
_L96_MASK = np.arange(0, 40, 2, dtype=np.int64)
_L63_DT, _L63_SIGMA, _L63_RHO, _L63_BETA = 0.01, 10.0, 28.0, 8.0 / 3.0


def epanechnikov_hopt(n, d):
    """MISE-optimal bandwidth of the Epanechnikov kernel, h_opt = A*n^(-1/(d+4)).

    A = [8 c_d^{-1} (d+4) (2 sqrt(pi))^d]^{1/(d+4)} with
    c_d = pi^{d/2}/Gamma(d/2+1). For d=1, A is about 2.345.
    """
    log_cd = (d / 2.0) * math.log(math.pi) - math.lgamma(d / 2.0 + 1.0)
    logA = (1.0 / (d + 4.0)) * (
        math.log(8.0) - log_cd + math.log(d + 4.0) + d * math.log(2.0 * math.sqrt(math.pi)))
    return math.exp(logA) * n ** (-1.0 / (d + 4.0))


# =====================================================================
# Finishing step: logmeanexp, the estimate, sorted systematic resampling and the Epanechnikov regularization (sequential and deterministic)
# =====================================================================
@njit(cache=True)
def _finish_rpf(X, ll, u_offset, u_base, h):
    n = X.shape[0]; D = X.shape[1]
    m = ll[0]
    for i in range(1, n):
        if ll[i] > m:
            m = ll[i]
    ssum = 0.0
    for i in range(n):
        ssum += np.exp(ll[i] - m)
    logZ_inc = m + np.log(ssum / n)
    est = np.zeros(D)                                 # estimate: the weighted mean before resampling
    for i in range(n):
        w = np.exp(ll[i] - m) / ssum
        for d in range(D):
            est[d] += w * X[i, d]
    # sorted/correlated systematic resampling, ranked by the first dimension, with a shared offset
    val = np.empty(n)
    for i in range(n):
        val[i] = X[i, 0]
    order = np.argsort(val)
    Xn = np.empty_like(X)
    k = 0
    cum = np.exp(ll[order[0]] - m) / ssum
    for kk in range(n):
        pos = (u_offset + kk) / n
        while cum < pos and k < n - 1:
            k += 1
            cum += np.exp(ll[order[k]] - m) / ssum
        for d in range(D):
            Xn[kk, d] = X[order[k], d]
    # Epanechnikov regularization: Xn += h * u_base * Sigma^{1/2}
    if h > 0.0:
        mean = np.zeros(D)
        for k in range(n):
            for d in range(D):
                mean[d] += Xn[k, d]
        for d in range(D):
            mean[d] /= n
        Sigma = np.zeros((D, D))                       # empirical covariance (unbiased, n-1)
        for k in range(n):
            for i in range(D):
                a = Xn[k, i] - mean[i]
                for j in range(D):
                    Sigma[i, j] += a * (Xn[k, j] - mean[j])
        denom = n - 1 if n > 1 else 1
        for i in range(D):
            for j in range(D):
                Sigma[i, j] /= denom
            Sigma[i, i] += _JITTER
        evals, evecs = np.linalg.eigh(Sigma)
        sq = np.empty(D)
        for l in range(D):
            ev = evals[l]
            sq[l] = np.sqrt(ev if ev > _JITTER else _JITTER)
        S12 = np.zeros((D, D))                          # Σ^{1/2} = evecs·diag(√ev)·evecs^T
        for i in range(D):
            for j in range(D):
                acc = 0.0
                for l in range(D):
                    acc += evecs[i, l] * sq[l] * evecs[j, l]
                S12[i, j] = acc
        for k in range(n):                             # Xn[k] += h · (u_base[k] · Σ^{1/2})
            for d in range(D):
                acc = 0.0
                for j in range(D):
                    acc += u_base[k, j] * S12[d, j]
                Xn[k, d] += h * acc
    for i in range(n):
        for d in range(D):
            X[i, d] = Xn[i, d]
    if not np.isfinite(logZ_inc):
        logZ_inc = -np.inf
    return logZ_inc, est


# =====================================================================
# Per-model RPF step: forecast at the true sys, log-likelihood at the true obs, then _finish_rpf
# =====================================================================
@njit(cache=True)
def _step_rpf_rw(X, sys, obsstd, h, obs_t, xi_obs, u_off, u_base, oi):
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
    return _finish_rpf(X, ll, u_off, u_base, h)


@njit(cache=True)
def _step_rpf_l63(X, sys, obsstd, h, obs_t, xi_obs, u_off, u_base, oi):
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
    return _finish_rpf(X, ll, u_off, u_base, h)


@njit(parallel=True, cache=True)
def _step_rpf_l96(X, sys, obsstd, h, obs_t, xi_obs, u_off, u_base, oi):
    n = X.shape[0]; D = X.shape[1]
    var = obsstd * obsstd
    Dobs = _L96_MASK.shape[0]
    cnst = 0.5 * Dobs * np.log(2.0 * np.pi * var)
    ll = np.empty(n)
    for i in prange(n):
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
    return _finish_rpf(X, ll, u_off, u_base, h)


_STEP_RPF = {"rw": _step_rpf_rw, "l63": _step_rpf_l63, "l96": _step_rpf_l96}


def step_rpf(key, X, sys_fixed, obs_fixed, h, obs_t, xi_obs, u_off, u_base, oi):
    """Process one observation step of the RPF.

    Advances and regularizes X(n,D) and returns (the increment of logZ,
    est(D,)). sys_fixed and obs_fixed are scalars fixed at the true values and
    h = c*h_opt(n,D). The only common random numbers are xi_obs, u_off and
    u_base.
    """
    return _STEP_RPF[key](X, float(sys_fixed), float(obs_fixed), float(h),
                          obs_t, xi_obs, float(u_off), u_base, int(oi))
