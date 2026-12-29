# -*- coding: utf-8 -*-
"""
Pre-generation of common random numbers (CRN) and their on-disk form (2 modes)
==============================================================================
Measured sizes: the CRN noise array (T*oi, N, D) differs by orders of magnitude
between models.
  RW  : (1500,2048,1)   ~ 12MB   -> materialized (generated in full, saved to
                                    .npz and reloaded)
  L63 : (2000,1024,3)   ~ 24MB   -> materialized
  L96 : (20000,9000,40) ~ 28.8GB -> too large to save -> streamed (only the
                                    seed is saved and the noise is regenerated
                                    segment by segment at run time)

In both modes the random numbers are **shared by every configuration at each
observation step**: the time-outer orchestration draws them once per step and
passes them to all active configurations. Even on L96 this holds only one step,
(oi,n,D) = 14.4MB, in memory at a time, so memory does not blow up.
Reproducibility comes from the stored array in materialized mode and from the
seed, recorded in the manifest, in streamed mode.

The orchestration follows Algorithm 1 of the paper (time-outer: at each t, draw
the shared noise and loop over the active configurations).
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone

import numpy as np
from numpy.random import SeedSequence, default_rng

from PF import load_data

# Size limit for materializing (bytes). Models above it (L96) are streamed.
MATERIALIZE_MAX_BYTES = 1_000_000_000   # 1GB

# Same physical core count as numba. Used to parallelize the streamed noise
# generation across threads (numpy releases the GIL while generating).
_NTHREADS = int(os.environ.get("OMP_NUM_THREADS") or 0) or (
    len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=_NTHREADS)
    return _POOL


class ThreadedNormal32:
    """Fill out= with standard normal float32 draws in parallel.

    The numpy bit generator releases the GIL while generating.
    SeedSequence(seed).spawn(threads) splits the stream into independent
    substreams, so the result is **exactly reproducible for the same seed and
    the same thread count**. This gives a ~7x speed-up on the L96 streamed
    noise generation, which was bottlenecked by sequential numpy (34ms/step).
    """
    def __init__(self, seed, threads=_NTHREADS):
        ss = SeedSequence(int(seed))
        self.rngs = [default_rng(s) for s in ss.spawn(threads)]
        self.threads = threads

    def fill(self, out):
        flat = out.ravel()
        n = flat.size
        cuts = np.linspace(0, n, self.threads + 1, dtype=np.int64)

        def job(rng, sl):
            rng.standard_normal(dtype=np.float32, out=sl)

        futs = [_pool().submit(job, self.rngs[k], flat[cuts[k]:cuts[k + 1]])
                for k in range(self.threads) if cuts[k] < cuts[k + 1]]
        wait(futs)
        return out


def crn_dir(model):
    d = model.data_dir / "crn"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _init_center(obs):
    c0 = float(np.nanmean(obs[:, 0]))
    return 0.0 if not np.isfinite(c0) else c0


def segment_bounds(T, n_ck):
    ck = sorted(set(int(round(T * k / (n_ck + 1))) for k in range(1, n_ck + 1)))
    b = [0] + [c for c in ck if 0 < c < T] + [T]
    return list(zip(b[:-1], b[1:]))


def particle_schedule(M, N, n_ck, T, eta=0.5):
    """Return each segment (t0, t1, n) under the screening and reallocation rule.

    Analysis only; no particle filter is run.
    """
    segs = segment_bounds(T, n_ck)
    B, n = M, max(1, N // M)
    out = []
    for si, (t0, t1) in enumerate(segs):
        out.append((t0, t1, n))
        if si < len(segs) - 1 and B > 1:
            keep = max(1, int(np.ceil(eta * B)))
            n = max(n, N // keep)
            B = keep
    return out


def _round_seed(seed, r):
    return int(seed) * 100003 + r


# =====================================================================
# Building and saving the search (zoom) CRN
# =====================================================================
def build_search_crn(model, key, N, M, R, n_ck, seed, dtype=np.float32, verbose=True):
    obs, _ = load_data(model)
    T, D, oi = len(obs), model.dim, model.obs_interval
    n0 = max(1, N // M)
    c0 = _init_center(obs)
    out = crn_dir(model)
    nbytes = T * oi * N * D * np.dtype(dtype).itemsize
    mode = "materialized" if nbytes <= MATERIALIZE_MAX_BYTES else "streamed"

    for r in range(R):
        rs = _round_seed(seed, r)
        rng = np.random.default_rng(rs)
        x0 = (rng.standard_normal((n0, D)) * 2.0).astype(dtype)
        x0[:, 0] += c0
        if mode == "materialized":
            xi = rng.standard_normal((T * oi, N, D)).astype(dtype)   # forecast noise shared by all configs
            u = rng.random(T).astype(np.float64)                      # offset shared by all configs
            np.savez(out / f"search_round{r}.npz", x0=x0, xi=xi, u=u)
        else:
            # streamed: save x0 only; xi/u are regenerated per segment at run
            # time from xi_seed
            np.savez(out / f"search_round{r}.npz", x0=x0, xi_seed=np.array([rs * 7 + 13]))
        if verbose:
            print(f"  [crn] search round{r}: mode={mode} x0{tuple(x0.shape)} "
                  f"(noise {nbytes/1e9:.2f}GB/round)")

    manifest = dict(model=model.name, key=key, kind="search", mode=mode, seed=int(seed),
                    N=int(N), M=int(M), R=int(R), n_ck=int(n_ck), T=int(T), D=int(D),
                    obs_interval=int(oi), n0=int(n0), c0=c0, dtype=np.dtype(dtype).name,
                    noise_bytes_per_round=int(nbytes),
                    created=datetime.now(timezone.utc).isoformat())
    (out / "manifest_search.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    if verbose:
        print(f"[+] saved search CRN ({mode}) -> {out}")
    return mode


class SearchRound:
    """CRN supply for one search round.

    The time-outer loop calls step(t, n) once per t, in increasing order of t.
    """
    def __init__(self, model, r, oi, D, dtype=np.float32):
        z = np.load(crn_dir(model) / f"search_round{r}.npz")
        self.x0 = z["x0"]
        self.oi, self.D, self.dtype = oi, D, dtype
        if "xi" in z:                      # materialized
            self.mode = "materialized"
            self.xi, self.u = z["xi"], z["u"]
        else:                              # streamed
            self.mode = "streamed"
            xs = int(z["xi_seed"][0])
            self._tn = ThreadedNormal32(xs)            # forecast noise (generated in parallel)
            self._urng = np.random.default_rng(xs + 1)  # resampling offset (scalar)
            self._buf, self._buf_n = None, -1

    def step(self, t, n):
        if self.mode == "materialized":
            return self.xi[t * self.oi:(t + 1) * self.oi, :n, :], float(self.u[t])
        if n != self._buf_n:                            # n changes from segment to segment
            self._buf = np.empty((self.oi, n, self.D), dtype=self.dtype)
            self._buf_n = n
        self._tn.fill(self._buf)                        # in place and parallel; shared by all configs at this step
        return self._buf, float(self._urng.random())


def load_search_round(model, r):
    import json as _j
    mf = _j.loads((crn_dir(model) / "manifest_search.json").read_text())
    return SearchRound(model, r, mf["obs_interval"], mf["D"], np.dtype(mf["dtype"]).type)


# =====================================================================
# Reference CRN (independent across configs, streamed from a seed;
# reproducibility is carried by the seed)
# =====================================================================
class ReferenceConfig:
    """One configuration of the reference evaluation.

    The initial cloud is shared by all configurations (seed), while the
    forecast noise and the resampling offset are independent across
    configurations (seed+7*(ci+1)). step is called in increasing order of t
    under a config-outer loop, not a time-outer one, so that each configuration
    is evaluated honestly and independently.
    """
    def __init__(self, model, ci, n_eval, seed, dtype=np.float32):
        obs, _ = load_data(model)
        self.oi, self.D = model.obs_interval, model.dim
        self.dtype = dtype
        c0 = _init_center(obs)
        rng0 = np.random.default_rng(seed)                      # shared initial cloud
        x0 = (rng0.standard_normal((n_eval, self.D)) * 2.0).astype(dtype)
        x0[:, 0] += c0
        self.x0 = x0
        cs = seed + 7 * (ci + 1)                                # independent per config
        self._tn = ThreadedNormal32(cs)
        self._urng = np.random.default_rng(cs + 1)
        self._buf, self._buf_n = None, -1

    def step(self, t, n):
        if n != self._buf_n:
            self._buf = np.empty((self.oi, n, self.D), dtype=self.dtype)
            self._buf_n = n
        self._tn.fill(self._buf)
        return self._buf, float(self._urng.random())


def save_reference_manifest(model, key, n_eval, n_cfg, seed, tag=""):
    out = crn_dir(model)
    manifest = dict(model=model.name, key=key, kind="reference", tag=tag, mode="streamed",
                    seed=int(seed), n_eval=int(n_eval), n_cfg=int(n_cfg),
                    created=datetime.now(timezone.utc).isoformat())
    (out / f"manifest_reference{tag}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


# =====================================================================
# CRN for the RPF (forecast noise + offset + Epanechnikov regularization basis
# u_base; all streamed from seeds)
# =====================================================================
def _epanechnikov_base(tn_dir, urng, buf, D):
    """Epanechnikov (unit ball) basis sample u of shape (n,D).

    Direction ~ Uniform(S^{D-1}), radius r = sqrt(Beta(D/2,2)). The directions
    are generated in parallel (tn_dir) and the Beta radius comes from urng.
    Returns u_base, built from the draws written into buf.
    """
    tn_dir.fill(buf)                                    # source of the directions (standard normal, n,D)
    n = buf.shape[0]
    norms = np.sqrt(np.sum(buf.astype(np.float64) ** 2, axis=1))
    np.maximum(norms, 1e-12, out=norms)
    Bbeta = urng.beta(D / 2.0, 2.0, size=n)             # shared squared radius
    r = np.sqrt(Bbeta)
    return (buf.astype(np.float64) / norms[:, None]) * r[:, None]


class _RpfStream:
    """Per-step CRN supply for the RPF: forecast noise xi, offset, and the
    regularization basis u_base."""
    def __init__(self, xi_seed, dir_seed, u_seed, oi, D, dtype=np.float32):
        self.oi, self.D, self.dtype = oi, D, dtype
        self._tn_xi = ThreadedNormal32(xi_seed)
        self._tn_dir = ThreadedNormal32(dir_seed)
        self._urng = np.random.default_rng(u_seed)
        self._xib, self._dirb, self._bn = None, None, -1

    def step(self, t, n):
        if n != self._bn:
            self._xib = np.empty((self.oi, n, self.D), dtype=self.dtype)
            self._dirb = np.empty((n, self.D), dtype=self.dtype)
            self._bn = n
        self._tn_xi.fill(self._xib)
        u_base = _epanechnikov_base(self._tn_dir, self._urng, self._dirb, self.D)
        return self._xib, float(self._urng.random()), u_base


class RpfSearchRound:
    """RPF CRN for one search round.

    Every c-configuration shares the same xi, offset and u_base (this is the
    coupling), and x0 is a shared initial cloud.
    """
    def __init__(self, round_seed, n0, c0, oi, D):
        rng = np.random.default_rng(round_seed)
        x0 = (rng.standard_normal((n0, D)) * 2.0)
        x0[:, 0] += c0
        self.x0 = x0
        self._s = _RpfStream(round_seed, round_seed * 7 + 13, round_seed + 1, oi, D)

    def step(self, t, n):
        return self._s.step(t, n)


class RpfReferenceConfig:
    """One configuration of the RPF reference evaluation.

    The initial cloud is shared by all configurations (seed), while xi and
    u_base are independent across configurations (seed+7*(ci+1)).
    """
    def __init__(self, ci, n_eval, c0, seed, oi, D):
        rng0 = np.random.default_rng(seed)
        x0 = (rng0.standard_normal((n_eval, D)) * 2.0)
        x0[:, 0] += c0
        self.x0 = x0
        cs = seed + 7 * (ci + 1)
        self._s = _RpfStream(cs, cs * 7 + 13, cs + 1, oi, D)

    def step(self, t, n):
        return self._s.step(t, n)


def save_rpf_manifest(model, key, kind, seed, N, M=None, R=None, tag=""):
    out = crn_dir(model)
    manifest = dict(model=model.name, key=key, kind=f"rpf_{kind}", mode="streamed",
                    seed=int(seed), N=int(N), M=(int(M) if M else None),
                    R=(int(R) if R else None), tag=tag,
                    created=datetime.now(timezone.utc).isoformat())
    (out / f"manifest_rpf_{kind}{tag}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
