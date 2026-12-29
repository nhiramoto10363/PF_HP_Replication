# -*- coding: utf-8 -*-
"""Appendix table: sensitivity measures for the shrink factor gamma and the
expansion factor psi.

Summarizes the sensitivity to the refinement factors through the spread of
ref logZ, RMSE and the incumbent across the (gamma, psi) cells, which are the
nine seed-averaged rows of _agg.csv. worst delta logZ is the logZ of the worst
cell minus grid-best.

Output: Results/plots/table_sens_zoom.tex and .csv (noise-scale task, where
the incumbent is (sigma_sys, sigma_obs))
      Results/plots/table_sens_rpf.tex/.csv   (RPF bandwidth, incumbent = c)
"""
import os
import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
import numpy as np
import pandas as pd
from system_models import ROOT, MODELS

R = ROOT / "Results"; SENS = R / "sensitivity"; GRID = R / "grid_search"; PLOTS = R / "plots"
MNAME = {"rw": "RandomWalk", "l63": "Lorenz-63", "l96": "Lorenz-96"}


def gridbest_logZ(key, task):
    """Reference grid-best logZ.

    The noise-scale task uses grid_sweep_ and the RPF task rpf_grid_sweep_,
    since the RPF task fixes the noise at the data-generating values and
    searches over c alone, giving a different reference landscape.
    """
    pref = "rpf_grid_sweep" if task == "rpf" else "grid_sweep"
    m = pd.read_csv(GRID / f"{pref}_{key}_mean.csv")
    return float(m[m["is_mean_grid_best"]].iloc[0]["logZ_mean"])


def _pm(m, s, d=3):
    return f"${m:.{d}f} \\pm {s:.{d}f}$"


def build(task, inc_cols, inc_hdr, inc_dec):
    """task is 'zoom' or 'rpf'; inc_cols lists the agg column names and
    inc_hdr the LaTeX headers.
    """
    rows_tex, rows_csv = [], []
    for key in ["rw", "l63", "l96"]:
        a = pd.read_csv(SENS / f"sens_{task}_{key}_agg.csv")   # nine cells
        gz = gridbest_logZ(key, task)
        lz = a["ref_logZ_mean"].to_numpy()                     # seed-averaged logZ of each cell
        worst = float(lz.min() - gz)                           # shortfall of the worst cell relative to grid-best
        worst_pct = 100.0 * abs(worst) / abs(gz)
        rm = a["ref_rmse_mean"].to_numpy()
        cells = [_pm(lz.mean(), lz.std(), 1),
                 f"${worst:.1f}$ ({worst_pct:.2f}\\%)",
                 _pm(rm.mean(), rm.std(), 3)]
        csv = [MNAME[key], f"{lz.mean():.1f}", f"{lz.std():.1f}", f"{worst:.1f}",
               f"{worst_pct:.2f}", f"{rm.mean():.3f}", f"{rm.std():.3f}"]
        for col, dec in zip(inc_cols, inc_dec):
            v = a[col].to_numpy()
            cells.append(_pm(v.mean(), v.std(), dec))
            csv += [f"{v.mean():.{dec}f}", f"{v.std():.{dec}f}"]
        rows_tex.append(f"{MNAME[key]} & " + " & ".join(cells) + r" \\")
        rows_csv.append(csv)

    ncol = 4 + len(inc_cols)
    head = (r"Model & $\log Z$ (mean$\pm$std) & Worst $\Delta\log Z$ & "
            r"RMSE (mean$\pm$std) & " + " & ".join(inc_hdr) + r" \\")
    cap = {
        "zoom": (r"Refinement-factor sensitivity on the noise-scale task. "
                 r"Statistics are taken over the $3\times3$ grid of shrink/expansion "
                 r"factors $\gamma\in\{0.3,0.5,0.7\}$, $\psi\in\{1.5,2,3\}$ "
                 r"(each cell seed-averaged over 3 seeds). "
                 r"Worst $\Delta\log Z$ is the lowest-scoring cell minus the grid-best "
                 r"$\log Z$ (percentage of $|\log Z|$ in parentheses); "
                 r"$\hat\sigma_{\rm sys}$ and $\hat\sigma_{\rm obs}$ are the selected "
                 r"noise scales."),
        "rpf": (r"Refinement-factor sensitivity on the RPF bandwidth task, over the same "
                r"$3\times3$ grid of $(\gamma,\psi)$. Columns as in the noise-scale table; "
                r"$\hat c$ is the selected bandwidth multiplier."),
    }[task]
    lab = {"zoom": "tab:sens_zoom", "rpf": "tab:sens_rpf"}[task]
    tex = "\n".join([
        r"\begin{table}[htbp]", r"\centering", rf"\caption{{{cap}}}", rf"\label{{{lab}}}",
        r"\small", r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{l{'r'*(ncol-1)}}}", r"\toprule", head, r"\midrule",
        *rows_tex, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (PLOTS / f"table_sens_{task}.tex").write_text(tex)

    hdr_csv = ["Model", "logZ_mean", "logZ_std", "worst_dlogZ", "worst_pct",
               "rmse_mean", "rmse_std"]
    for c in inc_cols:
        base = c.replace("_mean", "")
        hdr_csv += [f"{base}_mean", f"{base}_std"]
    pd.DataFrame(rows_csv, columns=hdr_csv).to_csv(PLOTS / f"table_sens_{task}.csv", index=False)
    print(f"[+] Saved: table_sens_{task}.tex / .csv")


if __name__ == "__main__":
    build("zoom", ["inc_sys_mean", "inc_obs_mean"],
          [r"$\hat\sigma_{\rm sys}$", r"$\hat\sigma_{\rm obs}$"], [3, 3])
    build("rpf", ["inc_c_mean"], [r"$\hat c$"], [3])
