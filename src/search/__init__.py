# -*- coding: utf-8 -*-
"""The search algorithms themselves (a function library).

  - zoom     : the proposed method (inner screening with particle
               reallocation plus outer zoom refinement, common random
               numbers, time-outer), the reference, and the region helpers
               (region_box / sample_region / refine_region /
               default_checkpoints / build_configs)
  - settings : canonical settings of the three models (ZOOM_SETTINGS /
               GRID_SETTINGS / fixed hyperparameters)

Parallelism is concentrated in pf_kernel, which computes one observation step
over the particles; the random numbers come from crn.py. Run with
`estimate/run_{proposed,grid}_{noise,bandwidth}.py <key>`, whose core is in
driver_*.py; aggregation lives in `aggregate/` and plotting in `plots/` and
`aggregate/make_figures.py`.
"""
