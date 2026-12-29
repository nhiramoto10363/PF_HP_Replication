# Particle Reallocation Search (PRS)

Reference implementation and reproduction scripts for

> N. Hiramoto, G. Ueno, and D. Murakami.
> *Particle Reallocation Search for hyperparameter tuning of particle filters.*
> Submitted to **Nonlinear Processes in Geophysics**.

PRS is a hyperparameter search for particle filters that runs under a fixed
total computational cost. It screens many candidates with small ensembles,
discards poorly scoring ones at intermediate screening times, and reallocates
the released particles to the survivors by deterministic duplication, so that
the surviving filters are continued rather than restarted. Candidates are
compared under common random numbers, and the search region is repeatedly
recentered and rescaled around the best configuration found so far.

## Requirements

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

The particle-filter kernels are JIT-compiled with Numba and parallelized over
the particle axis. Set the thread count explicitly if you want reproducible
timings:

```bash
export NUMBA_NUM_THREADS=8
export OMP_NUM_THREADS=8
```

Results are invariant to the thread count because the random numbers are drawn
from a fixed common-random-number stream; only the run time changes.

## Layout

```
src/
  system_models.py        model definitions and dataset loaders (RandomWalk, Lorenz-63, Lorenz-96)
  PF.py, pf_kernel.py     bootstrap particle filter and its Numba kernels
  rpf_kernel.py           regularized particle filter (Epanechnikov kernel)
  crn.py                  common-random-number streams and their on-disk cache
  search/
    settings.py           canonical settings that reproduce every figure and table
    zoom.py               PRS: screening, particle reallocation, region refinement
    rpf.py                PRS applied to the RPF bandwidth
  estimate/               entry points, one per experiment
  aggregate/, plots/      aggregation, figures and LaTeX tables
Data/
  src/                    dataset generation scripts
  RandomWalk/, Lorenz63/, Lorenz96/
                          observations.parquet, true_states.parquet, metadata.json
Results/                  scores, selected configurations, figures
job.sh                    Lorenz-96 full suite for a PBS cluster
run_all_sensitivity.sh    gamma/psi sensitivity sweep
```

`src/search/settings.py` is the single source of truth for the experimental
configuration. The entry points read it, so every script below runs without
tuning arguments and reproduces the values reported in the paper.

## Data

The datasets are synthetic. The observations and true states used in the paper
are included under `Data/`, so the experiments can be run as they are. To
regenerate them from scratch:

```bash
python Data/src/regenerate_datasets.py
```

This overwrites `observations.parquet` and `true_states.parquet` for all three
models using the seeds recorded in each `metadata.json`.

Common random numbers are cached under `Data/<model>/crn/`. That cache is
**not** distributed because it is large (of the order of 1 GB for Lorenz-63)
and fully regenerable: it is rebuilt automatically on the first run of a
search.

## Reproducing the experiments

`<model>` is one of `rw` (RandomWalk), `l63` (Lorenz-63), `l96` (Lorenz-96).

**Experiment 1 — noise-scale tuning** (Sect. 4.1). Tunes the system- and
observation-noise scales.

```bash
python src/estimate/run_proposed_noise.py <model>          # PRS
python src/estimate/run_grid_noise.py     <model> --sweep  # exhaustive grid, seed-averaged
python src/estimate/run_dgp_noise.py      <model>          # data-generating scales, for reference
```

**Experiment 2 — regularized particle-filter bandwidth tuning** (Sect. 4.2).
Tunes a purely algorithm-side quantity, the bandwidth multiplier `c`.

```bash
python src/estimate/run_proposed_bandwidth.py <model>
python src/estimate/run_grid_bandwidth.py     <model> --sweep
```

**Sensitivity to the refinement factors** (Appendix A). Sweeps the shrink
factor gamma and the expansion factor psi.

```bash
python src/estimate/run_sensitivity_noise.py     <model>
python src/estimate/run_sensitivity_bandwidth.py <model>
# or, for all models at once:
./run_all_sensitivity.sh
```

**Figures and tables.** Once the CSV files for all three models are in
`Results/`:

```bash
python src/aggregate/make_figures.py
```

## Cost

RandomWalk and Lorenz-63 run on a workstation. Lorenz-96 is heavy: the grid
sweep is 100 configurations times 5 seeds at N = 9000 over T = 2000 steps with
an observation interval of 10, which is roughly 1e11 forecast evaluations.
`job.sh` runs the full Lorenz-96 suite on a PBS cluster; the submission used
for the paper was

```bash
qsub -l select=1:ncpus=48:mem=64gb -l walltime=10:00:00 job.sh
```

## License

MIT. See `LICENSE`.

## Citation

```bibtex
@article{Hiramoto2026PRS,
  author  = {Hiramoto, Naoki and Ueno, Genta and Murakami, Daisuke},
  title   = {Particle Reallocation Search for hyperparameter tuning of particle filters},
  journal = {Nonlinear Processes in Geophysics},
  year    = {2026},
  note    = {Submitted}
}
```
