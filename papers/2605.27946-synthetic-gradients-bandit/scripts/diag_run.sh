#!/bin/bash
# Follow-up diagnostics: entropy-coef 0.0 vs 0.01, extra seeds 3-5.
# Phase A: --policy-entropy-coef 0.0 (train.py default), seeds 0-2:
#          backprop; sg_same with SG lr 1e-5, 3e-5, 5e-3  (12 runs)
# Phase B: --policy-entropy-coef 0.01 (sweep settings unchanged), seeds 3-5:
#          backprop; sg_same with SG lr 1e-5, 3e-5        (9 runs)
# Everything else matches the author's sweep_sg_lr.sh invocation exactly.
# Results go to a NEW results folder (results/diag_<ts>/); the existing
# 20261201-062920_mse_sweep is not touched.
set -uo pipefail
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /work/sgprop/exp-mnist-bandit

export PUSH_REPO=chans/sgprop-mnist-bandit-repro
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
MAX_RUNS=6

# incremental pusher: watches exp-mnist-bandit/results/ (incl. results/diag_*)
python "$SCRIPTS_DIR/pusher.py" > /work/pusher_diag.log 2>&1 &
echo $! > /work/pusher_diag.pid

ROOT="/work/sgprop/exp-mnist-bandit/results/diag_$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ROOT"
echo "$ROOT" | tee "$SCRIPTS_DIR/diag_root.txt"

gate() { while [ "$(jobs -pr | wc -l | tr -d ' ')" -ge "$MAX_RUNS" ]; do sleep 5; done; }

pids=(); fails=0
run_one() {  # phase variant seed sg_lr entropy
  local phase="$1" variant="$2" seed="$3" sg_lr="$4" ent="$5"
  local out="$ROOT/$phase/$variant/seed_${seed}/sg_lr_${sg_lr}"
  mkdir -p "$out"
  printf '{"phase":"%s","variant":"%s","seed":%s,"sg_lr":"%s","policy_entropy_coef":%s,"output_dir":"%s"}\n' \
    "$phase" "$variant" "$seed" "$sg_lr" "$ent" "${out#"$ROOT"/}" >> "$ROOT/manifest.jsonl"
  gate
  local args=(--variant "$variant" --seed "$seed" --device auto
    --gradient-validation-size 256 --reward-eval-size 4000
    --policy-entropy-coef "$ent" --policy-lr 0.001 --output-dir "$out")
  if [ "$variant" != "backprop" ]; then
    args+=(--sg-lr "$sg_lr" --same-batch-sg-steps 2)
  fi
  echo "start phase=$phase variant=$variant seed=$seed sg_lr=$sg_lr entropy=$ent"
  python ablations/mse/train.py "${args[@]}" > "$out/run.log" 2>&1 &
  pids+=("$!")
}

echo "=== DIAG START $(date -u +%FT%TZ) root=$ROOT ==="
# Phase A: entropy 0.0, seeds 0-2
for seed in 0 1 2; do
  run_one A backprop "$seed" none 0.0
  for lr in 1e-5 3e-5 5e-3; do
    run_one A sg_same "$seed" "$lr" 0.0
  done
done
# Phase B: entropy 0.01, seeds 3-5
for seed in 3 4 5; do
  run_one B backprop "$seed" none 0.01
  for lr in 1e-5 3e-5; do
    run_one B sg_same "$seed" "$lr" 0.01
  done
done

for pid in "${pids[@]}"; do
  if ! wait "$pid"; then fails=$((fails+1)); fi
done
echo "=== DIAG RUNS DONE $(date -u +%FT%TZ) fails=$fails ==="

# final forced incremental push of run results
python "$SCRIPTS_DIR/pusher.py" --once >> /work/pusher_diag.log 2>&1

# aggregate + push analysis (phase A vs paper Table 4; phase B pooled 6-seed)
python "$SCRIPTS_DIR/diag_aggregate.py" "$ROOT" > /work/diag_aggregate.log 2>&1
echo "AGGREGATE_EXIT=$?" | tee -a /work/diag_aggregate.log
tail -60 /work/diag_aggregate.log
echo "=== DIAG ALL DONE $(date -u +%FT%TZ) fails=$fails ==="
