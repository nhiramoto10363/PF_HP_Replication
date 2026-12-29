# -*- coding: utf-8 -*-
"""
System models (shared component)
====================================
Definitions of the three state-space models handled by the particle filter:
RandomWalk, Lorenz-63 and Lorenz-96. All are numpy based and batched, and the
state tensor X is always (B, n, D), where B is the group of blocks, n the
number of particles and D the dimension. Each model provides `forecast`, which
uses a noise base shared by all blocks as the common random numbers, and
`loglik`.

This module collects the models only. Data I/O and the particle-filter
primitives live in `PF.py`, the search algorithms in `search/`, the entry
points in `estimate/` and the plotting in `plots/`.
"""
from pathlib import Path

import numpy as np

# Repository root. Data/ and Results/ sit directly under it.
ROOT = Path(__file__).resolve().parents[1]


# =====================================================================
# Models (numpy based and batched; X is always (B, n, D), and the noise base is shared as the common random numbers)
# =====================================================================
class RandomWalkModel:
    name, key, dim = "RandomWalk", "rw", 1
    data_dir = ROOT / "Data/RandomWalk"
    obs_interval, burn_in, max_steps = 1, 0, None

    def forecast(self, X, sys, rng):                # X (B,n,D), sys (B,)
        B, n, D = X.shape
        eps = rng.standard_normal((1, n, D))        # noise base shared by all blocks
        return X + eps * sys[:, None, None]

    def loglik(self, X, obs, obsstd):               # -> (B,n)
        var = (obsstd ** 2)[:, None]
        diff2 = (X[:, :, 0] - obs[0]) ** 2
        return -0.5 * diff2 / var - 0.5 * np.log(2 * np.pi * var)


class Lorenz63Model:
    name, key, dim = "Lorenz63", "l63", 3
    data_dir = ROOT / "Data/Lorenz63"
    obs_interval, burn_in, max_steps = 1, 500, 2000
    dt, sigma, rho, beta = 0.01, 10.0, 28.0, 8.0 / 3.0

    def forecast(self, X, sys, rng):
        x, y, z = X[:, :, 0], X[:, :, 1], X[:, :, 2]
        drift = np.stack([self.sigma * (y - x),
                          x * (self.rho - z) - y,
                          x * y - self.beta * z], axis=2)
        B, n, D = X.shape
        eps = rng.standard_normal((1, n, D))        # CRN
        return X + self.dt * drift + eps * sys[:, None, None]

    def loglik(self, X, obs, obsstd):
        var = (obsstd ** 2)[:, None]
        diff2 = np.sum((X - obs[None, None, :]) ** 2, axis=2)
        return -0.5 * diff2 / var - 0.5 * X.shape[2] * np.log(2 * np.pi * var)


class Lorenz96Model:
    name, key, dim = "Lorenz96", "l96", 40
    data_dir = ROOT / "Data/Lorenz96"
    obs_interval, burn_in, max_steps = 10, 50, None
    F, dt = 8.0, 0.005
    obs_mask = np.arange(0, 40, 2, dtype=np.int64)   # partial observation of the 20 even-indexed dimensions

    def forecast(self, X, sys, rng):                 # X (B,n,40)
        xp1 = np.roll(X, -1, axis=2)
        xm1 = np.roll(X, 1, axis=2)
        xm2 = np.roll(X, 2, axis=2)
        drift = (xp1 - xm2) * xm1 - X + self.F
        B, n, D = X.shape
        eps = rng.standard_normal((1, n, D))         # CRN
        return X + self.dt * drift + eps * sys[:, None, None]

    def loglik(self, X, obs, obsstd):                # partial observation (20 even-indexed dimensions)
        var = (obsstd ** 2)[:, None]
        y = obs[self.obs_mask]                        # (20,)
        diff2 = np.sum((X[:, :, self.obs_mask] - y[None, None, :]) ** 2, axis=2)
        Dobs = y.shape[0]
        return -0.5 * diff2 / var - 0.5 * Dobs * np.log(2 * np.pi * var)


MODELS = {"rw": RandomWalkModel, "l63": Lorenz63Model, "l96": Lorenz96Model}
