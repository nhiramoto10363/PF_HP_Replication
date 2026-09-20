# -*- coding: utf-8 -*-
"""Entry logic of the proposed method (Zoom + CRN, search over the sys/obs noise).

Reads the canonical settings (search.settings.ZOOM_SETTINGS), runs the zoom
search under a fixed seed and saves the result under Results/. Parallelism is
concentrated in pf_kernel, which computes one observation step over the
particles; the config axis, the rounds and the seeds are sequential.
"""
import time

import _paths  # noqa: F401
import pandas as pd

from system_models import MODELS
import pf_kernel
from crn import build_search_crn, save_reference_manifest
from search.settings import ZOOM_SETTINGS, ETA_KEEP, GAMMA
from search.zoom import zoom_search, reference, default_checkpoints
from _common import SEED, RESULTS


def run_proposed(key, seed=SEED):
    model = MODELS[key]()
    cfg = ZOOM_SETTINGS[key]
    M, N, R = cfg["M"], cfg["N"], cfg["rounds"]
    n_ck = default_checkpoints(M)
    region0 = (cfg["center"], cfg["width"])
    bounds = cfg["bounds"]

    print(f"=== MF-PF Search + Region Refinement (zoom): {model.name} ===")
    print(f"M={M} (sampling={cfg['sampling']}), rounds R={R}, gamma={GAMMA}, expand={cfg['expand']}, "
          f"budget N={N:,}, n0={N // M}, eta={ETA_KEEP}, checkpoints={n_ck}, "
          f"numba_threads={pf_kernel.num_threads()}")

    print("\n[crn] generate + save")
    t0 = time.perf_counter()
    mode = build_search_crn(model, key, N, M, R, n_ck, seed)
    save_reference_manifest(model, key, N, 1, seed, tag="_inc")
    print(f"  CRN build wall={time.perf_counter()-t0:.1f}s (mode={mode})")

    t0 = time.perf_counter()
    res = zoom_search(model, key, region0, M, N, ETA_KEEP, n_ck, R, GAMMA,
                      cfg["sampling"], bounds, seed=seed, verbose=True, expand=cfg["expand"])
    inc = res["inc_phi"]
    print(f"\nZOOM incumbent: (sys={inc[0]:g}, obs={inc[1]:g})  logZ={res['inc_logZ']:.2f}   "
          f"wall={time.perf_counter()-t0:.1f}s (incl. 1st-call compile)")

    # evaluate the per-round incumbent at the reference fidelity n=N, for the convergence figure; cached by Phi, so it is re-evaluated only on an improvement
    print(f"\n[reference] per-round incumbent @n=N={N:,} ...")
    ref_cache, round_rows, cum = {}, [], 0
    for h in res["history"]:
        phi = h["inc_phi"]
        kphi = (round(phi[0], 10), round(phi[1], 10))
        if kphi not in ref_cache:
            ref_cache[kphi] = reference(model, key, [phi], N, seed).iloc[0]
        rr = ref_cache[kphi]
        cum += h["cost"]
        (lo, hi) = h["box"]
        round_rows.append(dict(
            round=h["round"], box_sys_lo=float(lo[0]), box_sys_hi=float(hi[0]),
            box_obs_lo=float(lo[1]), box_obs_hi=float(hi[1]),
            winner_sys=h["winner"][0], winner_obs=h["winner"][1],
            winner_logZ_sh=float(h["winner_logZ"]), improved=bool(h["improved"]),
            inc_sys=float(phi[0]), inc_obs=float(phi[1]),
            ref_logZ=float(rr["logZ"]), ref_rmse=float(rr["rmse"]),
            round_cost=int(h["cost"]), cum_cost=int(cum)))
    ref_row = ref_cache[(round(inc[0], 10), round(inc[1], 10))].to_dict()
    total_cost = cum
    print(f"  final incumbent @N: logZ={ref_row['logZ']:.2f}  rmse={ref_row['rmse']}  "
          f"total_cost={total_cost:,}")
    rounds_csv = RESULTS / f"mf_search_{key}_rounds.csv"
    pd.DataFrame(round_rows).to_csv(rounds_csv, index=False)
    print(f"[+] Saved: {rounds_csv}")

    rows = []
    for h in res["history"]:
        wphi = h["winner"]
        for ci, (s, o) in enumerate(h["configs"]):
            rows.append(dict(round=h["round"], cfg=ci, sys=s, obs=o,
                             logZ_sh=float(h["logZ_all"][ci]),
                             is_round_winner=bool(s == wphi[0] and o == wphi[1]),
                             round_winner_logZ=float(h["winner_logZ"]),
                             is_incumbent=bool(s == inc[0] and o == inc[1])))
    out_csv = RESULTS / f"mf_search_{key}_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[+] Saved: {out_csv}")

    from plots.plot_zoom import plot_zoom
    plot_zoom(model, res, ref_row)
