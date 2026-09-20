# -*- coding: utf-8 -*-
"""
Tables for the paper (Tables 1 to 3)
====================================
Reads the Results/*.csv files written by run_*.py together with the settings,
and writes LaTeX (booktabs) and CSV to Results/plots/.

  - Table 1: experimental setup (dim, T, target PF, tuned params, grid size,
             target N)
  - Table 2: main result (grid search vs proposed: selected Phi, logZ,
             delta logZ, RMSE, cost ratio)
  - Table 3: RPF bandwidth (grid search vs proposed: selected bandwidth, logZ,
             delta logZ, RMSE, cost ratio)
  - Table DGP: Appendix B (grid optimum vs the data-generating values: logZ,
             delta logZ, RMSE). Run run_dgp_noise.py first to produce
             Results/dgp_reference_{key}.csv.
delta logZ is the logZ of the proposed method minus the logZ of grid-best,
both evaluated at the target particle count N. The cost ratio is
proposed cost / full-grid cost.
"""
import numpy as np
import pandas as pd

from system_models import ROOT, MODELS
from PF import load_data, load_true_noise
from search.settings import GRID_SETTINGS, RPF_SETTINGS, RPF_GRID_SETTINGS, GRID_SEEDS
from rpf_kernel import epanechnikov_hopt

RESULTS = ROOT / "Results"
PLOTS = RESULTS / "plots"
GRID_DIR = RESULTS / "grid_search"
KEYS = ["rw", "l63", "l96"]
NAMES = {"rw": "RandomWalk", "l63": "Lorenz-63", "l96": "Lorenz-96"}


def _obs_dim(model):
    return len(model.obs_mask) if hasattr(model, "obs_mask") else model.dim


def _T(model):
    return len(load_data(model)[0])


def _nseeds(mean_csv):
    """Number of seeds in the seed-averaged CSV, or 1 if it is absent.

    Used to multiply the full-grid cost by the number of seeds.
    """
    if mean_csv.exists():
        n = pd.read_csv(mean_csv)["n_seed"].max()
        return int(n) if pd.notna(n) else 1
    return 1


def _grid_cost(key, model):
    """full-grid cost = nconfig * N * T * (number of seeds).

    The grid ground truth is a seed average, so the denominator is the cost of
    all of its evaluations: cost ratio = proposed cost / full seed-averaged
    grid cost.
    """
    g = GRID_SETTINGS[key]
    nseeds = _nseeds(GRID_DIR / f"grid_sweep_{key}_mean.csv")
    return len(g["sys_list"]) * len(g["obs_list"]) * g["N"] * _T(model) * nseeds


def _save(name, header, rows, caption, label):
    PLOTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=header).to_csv(PLOTS / f"{name}.csv", index=False)
    col = "l" + "r" * (len(header) - 1)
    lines = [r"\begin{table}[htbp]", r"\centering", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", r"\small",
             f"\\begin{{tabular}}{{{col}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(str(x) for x in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PLOTS / f"{name}.tex").write_text("\n".join(lines))
    print(f"[+] Saved: {PLOTS / name}.tex / .csv")


# =====================================================================
# Table 1: experiment settings
# =====================================================================
def make_table1():
    header = ["Model", "State dim.", "Obs. dim.", "T", "Target PF", "Tuned params",
              "Grid size", "Ref. N"]
    rows = []
    for key in KEYS:
        m = MODELS[key]()
        g = GRID_SETTINGS[key]
        rows.append([NAMES[key], m.dim, _obs_dim(m), _T(m), "bootstrap PF",
                     r"$(\sigma_{\rm sys},\sigma_{\rm obs})$",
                     f"{len(g['sys_list'])}$\\times${len(g['obs_list'])}", f"{g['N']:,}"])
    # RPF experiment (three models, bandwidth only). Per-model values are joined as a/b/c.
    sd = "/".join(str(MODELS[k]().dim) for k in KEYS)
    od = "/".join(str(_obs_dim(MODELS[k]())) for k in KEYS)
    tt = "/".join(str(_T(MODELS[k]())) for k in KEYS)
    gs = "/".join(str(len(RPF_GRID_SETTINGS[k]["c_list"])) for k in KEYS)
    rn = "/".join(f"{RPF_GRID_SETTINGS[k]['N']:,}" for k in KEYS)
    rows.append(["RPF experiment", sd, od, tt, "regularized PF", r"bandwidth $h=c\,h_{\rm opt}$",
                 gs, rn])
    _save("table1_settings", header, rows,
          "Experiment settings. RPF row lists per-model values as RW/L63/L96.", "tab:settings_gen")


# =====================================================================
# Table 2: main result (grid search vs proposed)
# =====================================================================
def make_table2():
    from plots.figures import load_grid           # seed-averaged grid, falling back to a single seed if absent
    header = ["Model", "Method", r"Selected $\Phi$", r"$\log Z$", r"$\Delta\log Z$",
              "RMSE", "Cost ratio"]
    rows = []
    for key in KEYS:
        f_rnd = RESULTS / f"mf_search_{key}_rounds.csv"
        if not f_rnd.exists():
            print(f"  [table2] skip {key} (missing CSV)")
            continue
        m = MODELS[key]()
        grid, _ = load_grid(key)
        gb = grid[grid["is_best"]].iloc[0] if grid["is_best"].any() \
            else grid.loc[grid["logZ"].idxmax()]
        rnds = pd.read_csv(f_rnd).iloc[-1]
        gcost = _grid_cost(key, m)                 # already multiplied by the number of seeds
        pcost = int(rnds["cum_cost"])
        dlz = rnds["ref_logZ"] - gb["logZ"]
        rows.append([NAMES[key], "Grid search",
                     f"({gb['sys']:.3g}, {gb['obs']:.3g})", f"{gb['logZ']:.1f}", "0",
                     f"{gb['rmse']:.3f}", "1.00"])
        rows.append([NAMES[key], "PRS",
                     f"({rnds['inc_sys']:.3g}, {rnds['inc_obs']:.3g})", f"{rnds['ref_logZ']:.1f}",
                     f"{dlz:+.1f}", f"{rnds['ref_rmse']:.3f}", f"{pcost / gcost:.3f}"])
    _save("table2_main", header, rows,
          r"Noise-scale tuning: full grid search vs.\ PRS, evaluated at the same target "
          r"particle count $N$. The grid-search row is the seed-averaged grid optimum. $\Delta\log Z$ is the "
          r"PRS minus grid-best $\log Z$; the cost ratio is the PRS cost divided by "
          r"the full seed-averaged grid cost.", "tab:main")


# =====================================================================
# Table 3: RPF bandwidth search
# =====================================================================
def make_table3():
    from plots.figures import load_rpf_grid        # seed-averaged RPF grid, falling back to a single seed if absent
    header = ["Model", "Method", "Selected bandwidth", r"$\log Z$", r"$\Delta\log Z$",
              "RMSE", "Cost ratio"]
    rows = []
    for key in KEYS:
        f_rnd = RESULTS / f"rpf_{key}_rounds.csv"
        if not f_rnd.exists():
            print(f"  [table3] skip {key} (missing CSV)")
            continue
        m = MODELS[key]()
        gg = RPF_GRID_SETTINGS[key]
        h_opt = epanechnikov_hopt(gg["N"], m.dim)
        grid, _ = load_rpf_grid(key)
        gb = grid[grid["is_best"]].iloc[0] if grid["is_best"].any() \
            else grid.loc[grid["logZ"].idxmax()]
        rnds = pd.read_csv(f_rnd).iloc[-1]
        nseeds = _nseeds(GRID_DIR / f"rpf_grid_sweep_{key}_mean.csv")
        gcost = len(gg["c_list"]) * gg["N"] * _T(m) * nseeds
        pcost = int(rnds["cum_cost"])
        dlz = rnds["ref_logZ"] - gb["logZ"]
        rows.append([NAMES[key], "Grid search",
                     f"$c$={gb['c']:.3g} ($h$={gb['c']*h_opt:.3g})", f"{gb['logZ']:.1f}", "0",
                     f"{gb['rmse']:.3f}", "1.00"])
        rows.append([NAMES[key], "PRS",
                     f"$c$={rnds['inc_c']:.3g} ($h$={rnds['inc_h']:.3g})", f"{rnds['ref_logZ']:.1f}",
                     f"{dlz:+.1f}", f"{rnds['ref_rmse']:.3f}", f"{pcost / gcost:.3f}"])
    _save("table3_rpf", header, rows,
          r"RPF bandwidth tuning: seed-averaged full grid search vs.\ PRS (system/observation noise "
          r"fixed at the ground truth, only the bandwidth multiplier $c$ tuned), at the same target "
          r"particle count $N$. The cost ratio is the PRS cost divided by the full seed-averaged grid cost.",
          "tab:rpf")


# =====================================================================
# Table DGP (Appendix B): data-generating parameters vs grid optimum
# =====================================================================
def make_table_dgp():
    """Table of Appendix B.

    Compares the evaluation at the data-generating values
    (Results/dgp_reference_{key}.csv, seed averaged) with the seed-averaged
    grid optimum at the same fidelity N. delta logZ is the data-generating
    value minus grid-best.
    """
    from plots.figures import load_grid
    header = ["Model", "Configuration", r"$(\sigma_{\rm sys},\sigma_{\rm obs})$", r"$\log Z$",
              r"$\Delta\log Z$", "RMSE"]
    rows = []
    for key in KEYS:
        f_dgp = RESULTS / f"dgp_reference_{key}.csv"
        if not f_dgp.exists():
            print(f"  [table_dgp] skip {key} (missing {f_dgp.name}; run estimate/run_dgp_noise.py)")
            continue
        grid, _ = load_grid(key)
        gb = grid[grid["is_best"]].iloc[0] if grid["is_best"].any() \
            else grid.loc[grid["logZ"].idxmax()]
        d = pd.read_csv(f_dgp)
        d_lz = d["logZ"].where(np.isfinite(d["logZ"]))
        dgp_lz, dgp_rmse = d_lz.mean(), d["rmse"].mean()
        rows.append([NAMES[key], "Grid optimum", f"({gb['sys']:.3g}, {gb['obs']:.3g})",
                     f"{gb['logZ']:.1f}", "0", f"{gb['rmse']:.3f}"])
        rows.append([NAMES[key], "DGP", f"({d['sys'].iloc[0]:.3g}, {d['obs'].iloc[0]:.3g})",
                     f"{dgp_lz:.1f}", f"{dgp_lz - gb['logZ']:+.1f}", f"{dgp_rmse:.3f}"])
    if not rows:
        print("  [table_dgp] nothing to write")
        return
    _save("table_dgp", header, rows,
          r"Filter performance at the data-generating noise scales (DGP) and at the seed-averaged "
          r"grid optimum, both evaluated at the same target particle count $N$ over all $T$ time "
          r"steps and averaged over the same five seeds. $\Delta\log Z$ is the DGP minus the "
          r"grid-best $\log Z$.", "tab:dgp")
