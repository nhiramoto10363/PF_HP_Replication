# -*- coding: utf-8 -*-
"""
Data input and output (shared component)
==================================
I/O primitives that read the observation and truth parquet files. The
particle-filter computation kernels live in pf_kernel.py (numba njit), the
common random numbers in crn.py, and the search in search/zoom.py.
"""
import json

import numpy as np
import pandas as pd


def load_true_noise(model):
    """Read the true system and observation noise standard deviations used to
    generate the data, from Data/<model>/metadata.json.

    Used to fix sys and obs at their true values in the RPF bandwidth
    experiment.
    """
    meta = json.loads((model.data_dir / "metadata.json").read_text())
    return float(meta["system_noise_std"]), float(meta["obs_noise_std"])


def load_data(model):
    obs = pd.read_parquet(model.data_dir / "observations.parquet")
    if "t_index" in obs.columns:
        obs = obs.drop(columns=["t_index"])
    obs = obs.to_numpy(dtype=np.float64)
    truth = None
    tp = model.data_dir / "true_states.parquet"
    if tp.exists():
        tr = pd.read_parquet(tp)
        if "t_index" in tr.columns:
            tr = tr.drop(columns=["t_index"])
        truth = tr.to_numpy(dtype=np.float64)
    T = len(obs) if model.max_steps is None else min(model.max_steps, len(obs))
    return obs[:T], (None if truth is None else truth[:T])
