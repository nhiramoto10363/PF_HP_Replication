# -*- coding: utf-8 -*-
"""Entry logic of the RPF bandwidth experiment.

sys and obs are fixed at the data-generating values and only the bandwidth
multiplier c of the Epanechnikov regularization is treated, in 1D.
  - the proposed bandwidth search: run_rpf, a zoom search over c
  - the bandwidth grid search: run_rpf_grid / run_rpf_grid_sweep, a 1D grid
    over c
The aggregation lives in the aggregate package.
"""
import time

import _paths  # noqa: F401
import pandas as pd

from system_models import MODELS
from PF import load_true_noise
import pf_kernel
from crn import save_rpf_manifest
from search.settings import RPF_SETTINGS, RPF_GRID_SETTINGS, GRID_SEEDS, ETA_KEEP, GAMMA
from search.rpf import rpf_zoom_search, rpf_reference
from search.zoom import default_checkpoints
from rpf_kernel import epanechnikov_hopt
from _common import SEED, GRID_SEED, RESULTS, GRID_DIR


def run_rpf(key, seed=SEED):
    model = MODELS[key]()
    cfg = RPF_SETTINGS[key]
    M, N, R = cfg["M"], cfg["N"], cfg["rounds"]
    n_ck = default_checkpoints(M)
    sys_t, obs_t = load_true_noise(model)
    h_opt = epanechnikov_hopt(N // M, model.dim)

    print(f"=== RPF bandwidth search (1D, Epanechnikov post): {model.name} ===")
    print(f"fixed sys={sys_t}, obs={obs_t} (from metadata); M={M}, N={N:,}, R={R}, gamma={GAMMA}, "
          f"expand={cfg['expand']}, eta={ETA_KEEP}, checkpoints={n_ck}, numba_threads={pf_kernel.num_threads()}")
    print(f"bandwidth h=c·h_opt(n,d), h_opt(n0={N//M},d={model.dim})={h_opt:.4g}; "
          f"search c in [{cfg['bounds'][0]},{cfg['bounds'][1]}], center={cfg['center']}")
    save_rpf_manifest(model, key, "search", seed, N, M, R)

    t0 = time.perf_counter()
    res = rpf_zoom_search(model, key, cfg["center"], cfg["width"], M, N, ETA_KEEP, n_ck, R, GAMMA,
                          cfg["sampling"], cfg["bounds"], sys_t, obs_t, seed=seed, verbose=True,
                          expand=cfg["expand"])
    inc_c = res["inc_c"]
    print(f"\nRPF incumbent: c={inc_c:g} (h={inc_c*h_opt:.4g})  logZ={res['inc_logZ']:.2f}  "
          f"wall={time.perf_counter()-t0:.1f}s (incl. 1st-call compile)")

    # evaluate the per-round incumbent c at the reference fidelity n=N, cached by c
    print(f"\n[reference] per-round incumbent c @n=N={N:,} ...")
    h_opt_N = epanechnikov_hopt(N, model.dim)
    ref_cache, round_rows, cum = {}, [], 0
    for h in res["history"]:
        c = h["inc_c"]
        if c not in ref_cache:
            ref_cache[c] = rpf_reference(model, key, [c], N, sys_t, obs_t, seed).iloc[0]
        rr = ref_cache[c]
        cum += h["cost"]
        lo, hi = h["box"]
        round_rows.append(dict(
            round=h["round"], c_lo=float(lo), c_hi=float(hi),
            winner_c=float(h["winner"]), winner_logZ_sh=float(h["winner_logZ"]),
            improved=bool(h["improved"]), inc_c=float(c), inc_h=float(c * h_opt_N),
            ref_logZ=float(rr["logZ"]), ref_rmse=float(rr["rmse"]),
            round_cost=int(h["cost"]), cum_cost=int(cum)))
    ref_row = ref_cache[inc_c].to_dict()
    total_cost = cum
    print(f"  final incumbent c={inc_c:g} @N: logZ={ref_row['logZ']:.2f}  rmse={ref_row['rmse']}  "
          f"total_cost={total_cost:,}")
    rounds_csv = RESULTS / f"rpf_{key}_rounds.csv"
    pd.DataFrame(round_rows).to_csv(rounds_csv, index=False)
    print(f"[+] Saved: {rounds_csv}")

    rows = []
    for h in res["history"]:
        for ci, c in enumerate(h["c_configs"]):
            rows.append(dict(round=h["round"], cfg=ci, c=c, logZ_sh=float(h["logZ_all"][ci]),
                             is_round_winner=bool(c == h["winner"]),
                             round_winner_logZ=float(h["winner_logZ"]),
                             is_incumbent=bool(c == inc_c)))
    out_csv = RESULTS / f"rpf_{key}_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[+] Saved: {out_csv}")

    from plots.plot_rpf import plot_rpf
    plot_rpf(model, key, res, ref_row, h_opt)


def _rpf_grid_core(key, seed, out_csv, manifest_tag, plot=False):
    """Evaluate the RPF bandwidth grid for one seed, save it to out_csv and
    return a dict describing the best.

    The core shared by run_rpf_grid (canonical, single seed) and
    run_rpf_grid_sweep (multiple seeds).
    """
    model = MODELS[key]()
    g = RPF_GRID_SETTINGS[key]
    sys_t, obs_t = load_true_noise(model)
    N = g["N"]
    h_opt = epanechnikov_hopt(N, model.dim)
    print(f"=== RPF bandwidth grid ground truth: {model.name} "
          f"(|c|={len(g['c_list'])}, n=N={N:,}, seed={seed}, fixed sys={sys_t}, obs={obs_t}) ===")
    save_rpf_manifest(model, key, "grid", seed, N, tag=manifest_tag)
    t0 = time.perf_counter()
    ref = rpf_reference(model, key, g["c_list"], N, sys_t, obs_t, seed)
    print(f"  reference wall={time.perf_counter()-t0:.1f}s")
    cb = int(ref.loc[ref["logZ"].idxmax(), "cfg"])
    print(f"\ngrid-best (logZ) = c={g['c_list'][cb]:g} (h={g['c_list'][cb]*h_opt:.4g})  "
          f"logZ={ref.loc[ref.cfg == cb, 'logZ'].iloc[0]:.2f}")
    print(ref.sort_values("logZ", ascending=False).head(6)[["c", "logZ", "rmse"]].to_string(index=False))
    ref = ref.drop(columns=["_cost"])
    ref["seed"] = int(seed)
    ref["is_grid_best"] = ref["cfg"] == cb
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(out_csv, index=False)
    print(f"\n[+] Saved: {out_csv}")
    if plot:
        from plots.plot_rpf import plot_rpf_grid
        plot_rpf_grid(model, key, ref, h_opt)
    cbr = ref.loc[ref.cfg == cb].iloc[0]
    return dict(seed=int(seed), best_c=float(cbr["c"]), best_h=float(cbr["c"] * h_opt),
                best_logZ=float(cbr["logZ"]), best_rmse=float(cbr["rmse"]))


def run_rpf_grid(key, seed=GRID_SEED):
    """Canonical single-seed RPF grid ground truth.

    Saved directly under Results/, together with its figure.
    """
    _rpf_grid_core(key, seed, RESULTS / f"rpf_grid_{key}.csv", manifest_tag="_grid", plot=True)


def run_rpf_grid_sweep(key, seeds=None):
    """Evaluate the RPF bandwidth grid under several seeds, writing one file
    per seed to Results/grid_search/rpf_grid_{key}_seed{seed}.csv.

    Call aggregate.grid_aggregate.aggregate_rpf_grid_sweep separately to
    aggregate them.
    """
    seeds = list(GRID_SEEDS if seeds is None else seeds)
    print(f"########## RPF grid sweep: {key} over seeds {seeds} ##########")
    bests = []
    for seed in seeds:
        out_csv = GRID_DIR / f"rpf_grid_{key}_seed{seed}.csv"
        bests.append(_rpf_grid_core(key, seed, out_csv, manifest_tag=f"_grid_seed{seed}"))
        print()
    return bests
