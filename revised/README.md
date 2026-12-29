# Reproducing the revised manuscript

Start in `revised/`. The recorded results and the scripts for new simulations are independent. Use Python 3.11 and a fresh environment.

## Recreate the numerical results from the recorded runs

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

This command uses the CPU. It extracts `reference.zip` into a temporary directory and writes the following files to `output/reference/`. Repeating the command replaces these generated files.

| Manuscript | Output | Contents |
| --- | --- | --- |
| Fig. 1 | `fig_cost.png` | Score versus search cost |
| Table 2 | `tables/nnm.tex` | Rankings at the target and reduced particle counts |
| Table 3 | `tables/reach.tex` | First integer cost at which PRS reaches the baseline's cost-10 median and maintains that level through cost 10 |
| Table 4 | `tables/ablation.tex` | Paired score differences for six variants |
| Table 5 | `tables/elim.tex` | Early elimination, revisits and subsequent matches |
| Table A1 | `tables/enkf.tex` | Tuned filters, including the grid minimum RMSE |
| Table B1 | `tables/main.tex` | Scores and RMSEs at cost 10 |
| Table C1 | `tables/gp.tex` | Sensitivity to the shrinkage and expansion factors |

The LaTeX files contain the data rows. Table 1 describes the experimental settings in [prs/settings.py](prs/settings.py). See `tables.txt` for all rows in one file. The other reports give additional detail.

- `comparison.txt` lists both the score-maximizing and RMSE-minimizing grid points and the paired tests.
- `speed.txt` gives comparisons at individual costs and over costs 2 through 9.
- `recovery.txt` tracks eliminated candidates and the results for the first three rounds.

The archive contains 1,520 run records from an NVIDIA GeForce RTX 3090, three files of candidate re-evaluations and three EnKF comparison files. The search records retain the settings, seeds, costs, evaluation scores and traces. Machine hostnames were removed. Read these files with Python's `json` module, which accepts the non-finite values recorded for divergent runs. To inspect the files manually, run `python -m zipfile -e reference.zip reference`.

## Run the experiments on a GPU

Use a CUDA 12 toolkit with NVVM and a compatible NVIDIA driver. If the toolkit is installed in a custom location, set `CUDA_HOME` to that directory. The GPU tests use Numba CUDA and CuPy. Small tests may print low-occupancy warnings.

```bash
python -m pip install -r requirements-gpu.txt
python -m prs.tests.test_gpu
python -m prs.tests.test_enkf
python -m prs.run --backend gpu --grid y_smoke
```

The last command runs one shortened RandomWalk search. To inspect the full experiment list, rerun the experiments and build the results from your own runs, use the following commands.

```bash
python -m prs.paper --list
python -m prs.paper
python reproduce.py --from-runs
```

The full suite is computationally expensive. `python -m prs.paper --group u_grid` runs only the grid comparisons. The group names printed by `--list` correspond to these experiments.

| Groups | Experiments |
| --- | --- |
| `u_grid` | Full and reduced particle grids |
| `u_main`, `u_main_highd`, `u_sha_k`, `u_sha_k_highd` | Random search, BOHB and SHA with 32 candidates |
| `w_bo`, `w_bo_highd` | Gaussian process optimization with expected improvement at N and N/4 |
| `w_ablation`, `w_ablation_swm`, `x_main` | PRS across the eight problems, identified by `FIN = "prs_main_noInc"` |
| `x_sha`, `x_sha_swm` | SHA with 32k candidates, sharing the cost-1 result with the 32-candidate variant |
| `x_ablation`, `x_ablation_swm` | PRS variants |
| `y_gp`, `y_gp_swm` | Sensitivity to refinement factors |
| `diagnostics` | Full-size evaluations of screening candidates and EnKF comparisons. Run after `u_grid` and `w_ablation`. |

Each search or grid run writes one file under `prs/results/<group>_gpu/`. Running the same group again skips completed files. Use a separate copy of `revised/` for different machines or modified settings. Diagnostics are recomputed at the end of the suite. `--from-runs` checks for all expected files and writes to `output/rerun/`. It never falls back to the archived runs. Hardware, CUDA libraries and floating-point arithmetic can affect the new results.

## Synthetic data and CPU tests

Each dataset includes `data.npz` and `metadata.json`. The arrays used by the experiments are included. The following commands check regeneration in a temporary directory and test the CPU implementation.

```bash
python Data/src/regenerate_datasets.py --check
python -m prs.tests.test_core
```

To replace the bundled NPZ files with regenerated arrays, run `python Data/src/regenerate_datasets.py` without `--check`.

| Problem IDs | Dataset | Filter |
| --- | --- | --- |
| `rw` | `Data/RandomWalk` | Bootstrap |
| `l63s` | `Data/Lorenz63_sparse` | Bootstrap |
| `l96abs_lpf`, `l96abs_lpf5` | `Data/Lorenz96_abs` | Localized particle filter |
| `l96exp_pff`, `l96exp_pff5` | `Data/Lorenz96_exp` | Particle flow filter |
| `modrsw_lpf3`, `modrsw_lpf5` | `Data/modRSW` | Localized particle filter |

The auxiliary `Data/Lorenz63` and `Data/Lorenz96` inputs support implementation tests. The two nonlinear Lorenz-96 datasets also use the truth trajectory from `Data/Lorenz96`. For sparse Lorenz-63 the first observation initializes the ensemble and the remaining 2,499 observations are assimilated.

## Implementation

[prs/search/core.py](prs/search/core.py) implements PRS and the restart baselines. [prs/engine.py](prs/engine.py) handles particle allocation, scoring and costs. [prs/paper.py](prs/paper.py) selects the experiments used in the revised manuscript from the research code. The ten cost units in the comparisons are an upper limit. PRS can return a configuration after each completed round.

The shallow-water kernels in [prs/modrsw.py](prs/modrsw.py) and [prs/gpu.py](prs/gpu.py) adapt Thomas Kent's [modRSW_EnKF](https://github.com/tkent198/modRSW_EnKF). See [LICENSE-modRSW.txt](LICENSE-modRSW.txt).
