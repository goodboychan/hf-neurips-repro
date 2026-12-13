#!/usr/bin/env bash
# Root-cause check for the Table 4 reward gap: run the authors' MAIN experiment script (exp-mnist-bandit/main.py,
# jackyzyb/sgprop @ fb5c6e6) instead of the ablation script ablations/mse/train.py, at the settings App. K.1 states
# for Table 4: 1000 steps, learning rate 1e-3 for both methods, fixed mixing weight 0.5, the main experiments'
# sgprop setting (one SG step per policy step on the same batch, --reuse_policy_batch_for_sg, shared keys frozen in
# the SG phase), SG lr 5e-3 (Table 1, main experiments), 10 classes, p_flip 0.4, SparseNet 5 x 200, residual.
# main.py records evaluation reward only (no gradient MSE), at 20 evenly spaced steps (1, 53, ..., 1000).
# Usage: PYTHON=<python with torch 2.5.1 CPU> bash scripts/mainpy_check.sh [SEEDS="0 1 2"] [JOBS=10] [OUT=local/mainpy_check]
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9}"
JOBS="${JOBS:-10}"
OUT="${OUT:-$PAPER/local/mainpy_check}"
SG_LR="${SG_LR:-0.005}"
POLICY_LR="${POLICY_LR:-0.001}"
mkdir -p "$OUT/csv" "$OUT/logs"
cd "$PAPER/external/sgprop/exp-mnist-bandit"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON OUT SG_LR POLICY_LR
run_one() {
  local method="$1" seed="$2"
  "$PYTHON" main.py --policy_model sparse --method "$method" --method_name "k1_${method}" --seed "$seed" \
    --device cpu --results_dir "$OUT/csv" --classes 0 1 2 3 4 5 6 7 8 9 --p_flip 0.4 --n_dim 10 --num_layers 5 \
    --width 200 --num_slots 5 --num_parents 5 --train_steps 1000 --sg_steps_per_policy_step 1 --batch_size 64 \
    --eval_batch_size 4000 --policy_lr "$POLICY_LR" --sg_lr "$SG_LR" --theta_momentum 1.0 --residual \
    --reuse_policy_batch_for_sg --no_update_shared_keys_in_sg_phase --theta 0.5 0.5 0.5 0.5 0.5 \
    > "$OUT/logs/${method}_s${seed}.log" 2>&1
  echo "done $method seed $seed exit $?"
}
export -f run_one
for s in $SEEDS; do for m in backprop sgprop; do echo "$m $s"; done; done | xargs -P "$JOBS" -n 2 bash -c 'run_one "$0" "$1"'
