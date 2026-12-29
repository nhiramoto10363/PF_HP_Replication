#!/bin/bash
# Run the sensitivity analysis (noise and bandwidth) for every model
# (rw/l63/l96) in turn, with rounds=10 from settings.py.
# Passing model keys as arguments restricts the run to those models, for
# example: bash run_all_sensitivity.sh l63 l96
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src"
export NUMBA_NUM_THREADS="${NTHREADS:-$(nproc)}"
export OMP_NUM_THREADS="${NTHREADS:-$(nproc)}"
mkdir -p Results/sensitivity logs

MODELS=("$@")
if [ ${#MODELS[@]} -eq 0 ]; then MODELS=(rw l63 l96); fi

for key in "${MODELS[@]}"; do
  for kind in noise bandwidth; do
    log="logs/sens_${key}_${kind}.log"
    echo "==================== sens ${key} ${kind} ===================="
    t0=$SECONDS
    if python -u "src/estimate/run_sensitivity_${kind}.py" "$key" > "$log" 2>&1; then
      echo "  OK  ${key} ${kind}  ($((SECONDS-t0))s)  -> $log"
    else
      echo "  FAIL ${key} ${kind}  ($((SECONDS-t0))s)  -> $log  (tail:)"
      tail -5 "$log"
    fi
  done
done
echo "ALL SENSITIVITY DONE"
