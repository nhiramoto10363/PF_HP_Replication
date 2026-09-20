#!/bin/bash

set -euo pipefail

# run from the directory the job was submitted from, that is, the project root
cd "${PBS_O_WORKDIR:-$HOME}"

mkdir -p logs Results Results/grid_search
MAIN_LOG="logs/l96_full.${PBS_JOBID:-manual}.log"
exec >"$MAIN_LOG" 2>&1

module purge
module load intelpython3/2022.3.1

# =========================================================================
# Full Lorenz-96 suite (the heavy model), running every method under the
# unified hyperparameters.
#
# 2026-07-22: parameters unified for a fair comparison; src/search/settings.py
# is the single source of truth:
#   - grid search over (sys,obs): 10x10 = 100 configs, for every model
#   - number of outer rounds K=10, for every method
#   - shrink gamma=0.5 / expansion psi=1.2, for every method
#   - L96 true system noise 0.3, true observation noise 1.5, search region
#     sys in [0.1,1.0] and obs in [1.0,3.5]
#     (the data was regenerated with Data/src/regenerate_datasets.py)
#   - reference particle count N=9000, shared by the proposed method, the grid
#     and the RPF
#
# On L96, with obs_interval=10, N=9000 and T=2000, one config costs about
# 1.8e8 forecast evaluations. The grid sweep is 100 configs x 5 seeds, roughly
# 9e10, which is why it runs on the cluster; RW and L63 were run locally.
#
# Parallelism comes from the numba prange over particles within each particle
# filter step; configs, rounds and seeds are sequential. The allocated cores
# are handed to the numba threads. Thanks to the common random numbers the
# result is invariant to the thread count; only the speed changes.
#
# Suggested submission:
#   qsub -l select=1:ncpus=48:mem=64gb -l walltime=10:00:00 job.sh
# =========================================================================

# put src/ on the import path (each run_*.py also does this via import _paths; this is belt and braces)
export PYTHONPATH="${PBS_O_WORKDIR:-$PWD}/src:${PYTHONPATH:-}"

# hand the allocated core count to the numba/OpenMP threads (detected if unset)
NTHREADS=${NTHREADS:-$(nproc)}
export NUMBA_NUM_THREADS="${NTHREADS}"
export OMP_NUM_THREADS="${NTHREADS}"
echo "==================== Lorenz96 full suite (N unified via settings.py, threads=${NTHREADS}) ===================="

run() {  # run one script with a label; the first argument is the script name and the rest are CLI arguments
  local script="$1"; shift
  echo ""
  echo "-------------------- $script $* --------------------"
  python -u "src/estimate/$script" "$@"
}

# --- proposed method (Zoom+CRN, search over the sys/obs noise) and the noise grid-search ground truth ---
run run_proposed_noise.py l96
run run_grid_noise.py l96 --sweep        # grid ground truth (5 seeds, aggregated grid-best)

# --- proposed method (search over the RPF bandwidth c) and the bandwidth grid-search ground truth (sys/obs fixed at their true values) ---
run run_proposed_bandwidth.py l96
run run_grid_bandwidth.py l96 --sweep    # RPF grid ground truth (5 seeds)

# --- gamma/psi sensitivity analysis (robustness of the zoom refinement, for both the noise and the bandwidth searches) ---
run run_sensitivity_noise.py l96
run run_sensitivity_bandwidth.py l96

echo ""
echo "ALL L96 FULL SUITE DONE"
# once the CSV files of all three models are in place, build the figures and tables locally with: python src/aggregate/make_figures.py
