#!/bin/bash
# Local CPU timing of single author train.py runs with the Table 4 sweep arguments
# (ablations/mse/sweep_sg_lr.sh at the pinned commit). Used only for the cost projection
# before any Modal spending; the reported results come from modal_app.py.
#
# Usage: PYTHON=<python with torch 2.5.1 CPU> [VARIANTS="backprop sg_same"] bash scripts/local_timing.sh [threads]
# The author repo must be cloned at the pinned commit into external/sgprop, with MNIST
# downloaded into external/sgprop/exp-mnist-bandit/data.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the paper folder
PYTHON="${PYTHON:-python}"
THREADS="${1:-1}"
EXP="$HERE/external/sgprop/exp-mnist-bandit"
cd "$HERE"  # relative paths keep absolute local paths out of the logs
OUT="local/timing_t${THREADS}"
LOGDIR="logs/local_timing"
mkdir -p "$OUT" "$LOGDIR"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"

common=(--seed 0 --device cpu --gradient-validation-size 256 --reward-eval-size 4000
        --policy-entropy-coef 0.01 --policy-lr 0.001)
declare -A extra=(
  [backprop]="--variant backprop"
  [sg_same]="--variant sg_same --sg-lr 3e-5 --same-batch-sg-steps 2"
  [sg_fresh10]="--variant sg_fresh --sg-lr 1e-5 --sg-steps-per-policy-step 10"
)
pids=()
for name in ${VARIANTS:-backprop sg_same sg_fresh10}; do
  (
    log="$LOGDIR/${name}_seed0_t${THREADS}.log"
    echo "### $(date -u +%FT%TZ) $name threads=$THREADS args: ${extra[$name]} ${common[*]}" > "$log"
    start=$(date +%s.%N)
    # shellcheck disable=SC2086
    "$PYTHON" "$EXP/ablations/mse/train.py" ${extra[$name]} "${common[@]}" \
      --output-dir "$OUT/$name" >> "$log" 2>&1
    rc=$?
    end=$(date +%s.%N)
    printf '### exit %s wall %.1fs\n' "$rc" "$(echo "$end - $start" | bc)" >> "$log"
    tail -1 "$log"
  ) &
  pids+=("$!")
done
wait "${pids[@]}"
