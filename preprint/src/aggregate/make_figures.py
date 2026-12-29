# -*- coding: utf-8 -*-
"""Generate the figures and tables of the paper (reads Results/*.csv and writes to Results/plots/)
==============================================================
Run the scripts under estimate/ first to produce the CSV files, then run this script:
  run_proposed_noise.py / run_grid_noise.py --sweep /
  run_proposed_bandwidth.py / run_grid_bandwidth.py --sweep
Only the figures and tables used in the paper are generated:
  - fig1_landscape_simple.png : one figure for the three models, grid
                                landscape plus grid-best and incumbent
  - fig1b_bounds_combined.png : 6 panels, three models x two parameters,
                                convergence of the search bounds
  - fig3_rpf_combined.png     : one figure for the three models, RPF
                                bandwidth curves
  - fig_rpf_schematic.png     : three models x three rounds, the RPF search
                                process in the layout of the conceptual
                                figure but driven by real data
  - table2_main.tex (tab:main) / table3_rpf.tex (tab:rpf)
  - table_dgp.tex (tab:dgp, Appendix B) : run estimate/run_dgp_noise.py first
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # put src/ on the import path

from plots.figures import make_fig1_simple, make_fig1b_combined, make_fig3_combined
from plots.plot_schematic import make_schematic
from plots.plot_rpf_schematic import make_rpf_schematic
from plots.tables import make_table2, make_table3, make_table_dgp


def _try(fn, *a):
    try:
        fn(*a)
    except FileNotFoundError as e:
        print(f"  skip {fn.__name__}{a}: missing {e.filename}")


if __name__ == "__main__":
    print("== Figures (paper) ==")
    _try(make_schematic)          # fig_schematic_search.png (conceptual, not based on data)
    _try(make_rpf_schematic)      # fig_rpf_schematic.png (same layout, driven by real RPF data)
    _try(make_fig1_simple)        # fig1_landscape_simple.png
    _try(make_fig1b_combined)     # fig1b_bounds_combined.png
    _try(make_fig3_combined)      # fig3_rpf_combined.png
    print("== Tables (paper) ==")
    make_table2()                 # table2_main.tex (tab:main)
    make_table3()                 # table3_rpf.tex (tab:rpf)
    make_table_dgp()              # table_dgp.tex (tab:dgp, Appendix B)
