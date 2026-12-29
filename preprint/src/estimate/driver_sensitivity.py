# -*- coding: utf-8 -*-
"""Sensitivity to the shrink factor gamma and the expansion factor psi.

Tests the robustness of the zoom refinement hyperparameters. The outer zoom of
the proposed method updates the region width by "w *= gamma on improvement /
w *= psi on stagnation". Sweeping gamma and psi over a grid checks that the
estimate (the incumbent sys/obs for zoom, the bandwidth multiplier c for the
RPF) and the reference logZ/RMSE at n=N converge stably to the same good
region, that is, that the result is insensitive to how gamma and psi are
chosen. The search CRN depends only on (N,M,R,n_ck,seed) and is invariant to
gamma and psi, so it is built once per seed and reused across the whole
gamma x psi grid.
"""
import time

import _paths  # noqa: F401
import pandas as pd

from system_models import MODELS
from PF import load_true_noise
import pf_kernel
from crn import build_search_crn, save_reference_manifest, save_rpf_manifest
from search.settings import (ZOOM_SETTINGS, RPF_SETTINGS, ETA_KEEP,
                             SENS_GAMMAS, SENS_EXPANDS, SENS_SEEDS)
from search.zoom import zoom_search, reference, default_checkpoints
from search.rpf import rpf_zoom_search, rpf_reference
from rpf_kernel import epanechnikov_hopt
from _common import SENS_DIR


def _agg_sensitivity(df, value_cols):
    """Group by (gamma, expand) and aggregate the seed mean and standard
    deviation of value_cols, as a measure of stability.
    """
    grp = df.groupby(["gamma", "expand"])
    out = grp.size().reset_index(name="n_seed")
    for c in value_cols:
        stats = grp[c].agg(["mean", "std"]).reset_index()
        out = out.merge(stats.rename(columns={"mean": f"{c}_mean", "std": f"{c}_std"}),
                        on=["gamma", "expand"])
    return out


def _print_sens_summary(df, key, kind, est_cols):
    """Summarize the sensitivity analysis.

    Prints the spread of est_cols (the estimates) and of ref_logZ/ref_rmse
    across the whole grid. A smaller standard deviation or range means the
    result is less sensitive to how gamma and psi are chosen, that is, the
    search is more stable.
    """
    gstr = ", ".join(f"{g:g}" for g in sorted(df["gamma"].unique()))
    xstr = ", ".join(f"{x:g}" for x in sorted(df["expand"].unique()))
    print(f"\n===== sensitivity summary: {key} ({kind}) =====")
    print(f"grid: γ=[{gstr}] × ψ=[{xstr}] × {df['seed'].nunique()} seeds ({len(df)} runs)")
    for c in est_cols + ["ref_logZ", "ref_rmse"]:
        fmt = ".2f" if c == "ref_logZ" else ".4g"
        print(f"  {c:>9}: mean={df[c].mean():{fmt}}  std={df[c].std():{fmt}}  "
              f"range=[{df[c].min():{fmt}}, {df[c].max():{fmt}}]  "
              f"(CV={df[c].std() / (abs(df[c].mean()) + 1e-12):.1%})")
    agg = df.groupby(["gamma", "expand"])["ref_logZ"].mean()
    bg, bx = agg.idxmax(); wg, wx = agg.idxmin()
    print(f"  best  (γ,ψ) by mean ref_logZ: (γ={bg:g}, ψ={bx:g}) -> {agg.max():.2f}")
    print(f"  worst (γ,ψ) by mean ref_logZ: (γ={wg:g}, ψ={wx:g}) -> {agg.min():.2f}  "
          f"(spread {agg.max() - agg.min():.2f})")


def run_sensitivity(key, gammas=None, expands=None, seeds=None):
    """Sensitivity of the proposed method (zoom over sys/obs) to gamma and psi.

    Runs zoom_search over the gamma x psi x seed grid and evaluates each
    incumbent honestly at the reference fidelity n=N.
    Output, under Results/sensitivity/:
      sens_zoom_{key}.csv       raw data: the incumbent and its reference
                                evaluation per (seed, gamma, psi)
      sens_zoom_{key}_agg.csv   seed mean +/- std per (gamma, psi), as a
                                measure of stability
      sens_zoom_{key}.png       heatmap of the ref_logZ landscape with the
                                incumbents scattered on top
    """
    model = MODELS[key]()
    cfg = ZOOM_SETTINGS[key]
    M, N, R = cfg["M"], cfg["N"], cfg["rounds"]
    n_ck = default_checkpoints(M)
    region0 = (cfg["center"], cfg["width"])
    bounds = cfg["bounds"]
    gammas = list(SENS_GAMMAS if gammas is None else gammas)
    expands = list(SENS_EXPANDS if expands is None else expands)
    seeds = list(SENS_SEEDS if seeds is None else seeds)

    print(f"=== Sensitivity to shrink γ / expand ψ (zoom, sys/obs search): {model.name} ===")
    print(f"M={M}, N={N:,}, R={R}, eta={ETA_KEEP}, n_ck={n_ck}, numba_threads={pf_kernel.num_threads()}")
    print(f"grid: γ={gammas} × ψ={expands} × seeds={seeds} "
          f"({len(gammas) * len(expands) * len(seeds)} zoom runs + ref evals)")

    rows = []
    for seed in seeds:
        # the CRN is invariant to gamma and psi, so build it once per seed and reuse it across the grid
        build_search_crn(model, key, N, M, R, n_ck, seed, verbose=False)
        save_reference_manifest(model, key, N, 1, seed, tag="_sens")
        for gamma in gammas:
            for expand in expands:
                t0 = time.perf_counter()
                res = zoom_search(model, key, region0, M, N, ETA_KEEP, n_ck, R, gamma,
                                  cfg["sampling"], bounds, seed=seed, verbose=False, expand=expand)
                inc = res["inc_phi"]
                rr = reference(model, key, [inc], N, seed).iloc[0]
                n_improved = sum(bool(h["improved"]) for h in res["history"])
                rows.append(dict(seed=int(seed), gamma=float(gamma), expand=float(expand),
                                 inc_sys=float(inc[0]), inc_obs=float(inc[1]),
                                 inc_logZ_sh=float(res["inc_logZ"]),
                                 ref_logZ=float(rr["logZ"]), ref_rmse=float(rr["rmse"]),
                                 n_improved=int(n_improved),
                                 wall_s=round(time.perf_counter() - t0, 1)))
                print(f"  seed={seed} γ={gamma:g} ψ={expand:g}: "
                      f"inc=(sys={inc[0]:.4g}, obs={inc[1]:.4g})  "
                      f"ref_logZ={rr['logZ']:.2f} rmse={rr['rmse']:.4f}  "
                      f"[{n_improved}/{R} improved, {rows[-1]['wall_s']}s]")

    df = pd.DataFrame(rows)
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SENS_DIR / f"sens_zoom_{key}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[+] Saved: {out_csv}")
    agg = _agg_sensitivity(df, ["inc_sys", "inc_obs", "ref_logZ", "ref_rmse"])
    agg_csv = SENS_DIR / f"sens_zoom_{key}_agg.csv"
    agg.to_csv(agg_csv, index=False)
    print(f"[+] Saved: {agg_csv}")
    _print_sens_summary(df, key, "zoom", est_cols=["inc_sys", "inc_obs"])

    try:
        from plots.plot_sensitivity import plot_sensitivity
        plot_sensitivity(model, df, kind="zoom", est_cols=["inc_sys", "inc_obs"])
    except Exception as e:  # a plotting failure must not lose the numerical results
        print(f"  [warn] plot skipped: {e}")
    return df


def run_rpf_sensitivity(key, gammas=None, expands=None, seeds=None):
    """Sensitivity of the RPF bandwidth estimate to gamma and psi.

    A 1D zoom over c with sys/obs fixed at their true values. Runs
    rpf_zoom_search over the gamma x psi x seed grid and evaluates each
    incumbent c honestly at rpf_reference(n=N).
    Output, under Results/sensitivity/:
      sens_rpf_{key}.csv        raw data: the incumbent c and its reference
                                evaluation per (seed, gamma, psi)
      sens_rpf_{key}_agg.csv    seed mean +/- std per (gamma, psi), as a
                                measure of stability
      sens_rpf_{key}.png        heatmap of the ref_logZ landscape with the
                                incumbent c values scattered on top
    """
    model = MODELS[key]()
    cfg = RPF_SETTINGS[key]
    M, N, R = cfg["M"], cfg["N"], cfg["rounds"]
    n_ck = default_checkpoints(M)
    sys_t, obs_t = load_true_noise(model)
    h_opt = epanechnikov_hopt(N, model.dim)
    gammas = list(SENS_GAMMAS if gammas is None else gammas)
    expands = list(SENS_EXPANDS if expands is None else expands)
    seeds = list(SENS_SEEDS if seeds is None else seeds)

    print(f"=== Sensitivity to shrink γ / expand ψ (RPF 1D bandwidth c): {model.name} ===")
    print(f"fixed sys={sys_t}, obs={obs_t} (metadata); M={M}, N={N:,}, R={R}, eta={ETA_KEEP}, "
          f"n_ck={n_ck}, numba_threads={pf_kernel.num_threads()}")
    print(f"grid: γ={gammas} × ψ={expands} × seeds={seeds} "
          f"({len(gammas) * len(expands) * len(seeds)} rpf runs + ref evals)")

    rows = []
    for seed in seeds:
        # the RPF CRN is regenerated from the seed by rpf_zoom_search and rpf_reference, so no file is needed
        save_rpf_manifest(model, key, "search", seed, N, M, R, tag="_sens")
        for gamma in gammas:
            for expand in expands:
                t0 = time.perf_counter()
                res = rpf_zoom_search(model, key, cfg["center"], cfg["width"], M, N, ETA_KEEP,
                                      n_ck, R, gamma, cfg["sampling"], cfg["bounds"],
                                      sys_t, obs_t, seed=seed, verbose=False, expand=expand)
                inc_c = res["inc_c"]
                rr = rpf_reference(model, key, [inc_c], N, sys_t, obs_t, seed).iloc[0]
                n_improved = sum(bool(h["improved"]) for h in res["history"])
                rows.append(dict(seed=int(seed), gamma=float(gamma), expand=float(expand),
                                 inc_c=float(inc_c), inc_h=float(inc_c * h_opt),
                                 inc_logZ_sh=float(res["inc_logZ"]),
                                 ref_logZ=float(rr["logZ"]), ref_rmse=float(rr["rmse"]),
                                 n_improved=int(n_improved),
                                 wall_s=round(time.perf_counter() - t0, 1)))
                print(f"  seed={seed} γ={gamma:g} ψ={expand:g}: "
                      f"inc_c={inc_c:.4g} (h={inc_c * h_opt:.4g})  "
                      f"ref_logZ={rr['logZ']:.2f} rmse={rr['rmse']:.4f}  "
                      f"[{n_improved}/{R} improved, {rows[-1]['wall_s']}s]")

    df = pd.DataFrame(rows)
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = SENS_DIR / f"sens_rpf_{key}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n[+] Saved: {out_csv}")
    agg = _agg_sensitivity(df, ["inc_c", "ref_logZ", "ref_rmse"])
    agg_csv = SENS_DIR / f"sens_rpf_{key}_agg.csv"
    agg.to_csv(agg_csv, index=False)
    print(f"[+] Saved: {agg_csv}")
    _print_sens_summary(df, key, "rpf", est_cols=["inc_c"])

    try:
        from plots.plot_sensitivity import plot_sensitivity
        plot_sensitivity(model, df, kind="rpf", est_cols=["inc_c"])
    except Exception as e:
        print(f"  [warn] plot skipped: {e}")
    return df
