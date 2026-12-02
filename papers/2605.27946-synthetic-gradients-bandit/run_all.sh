#!/bin/bash
# Full 48-run sgprop MNIST-bandit sweep with incremental Hub pushes.
# Author code: https://github.com/jackyzyb/sgprop @ fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c
# Paper: https://arxiv.org/abs/2605.27946 (Table 4, Appendix K.1)
# Published copy: identical to the sweep run except that helper scripts
# (pusher.py, aggregate.py) resolve to scripts/ next to this file instead
# of the hardcoded /work/scripts used at run time.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$HERE/scripts"
cd /work/sgprop/exp-mnist-bandit

export DEVICE=auto
export MAX_RUNS=8
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

REPO_DIR=/work/sgprop/exp-mnist-bandit
EXTRA_DIR="$REPO_DIR/push_extra"
mkdir -p "$EXTRA_DIR"

# 1. Start incremental pusher in background (results -> dataset repo every 2 min)
python "$SCRIPTS_DIR/pusher.py" > /work/pusher.log 2>&1 &
PUSHER_PID=$!
echo "PUSHER_PID=$PUSHER_PID" | tee "$EXTRA_DIR/pusher.pid"

# 2. Record environment BEFORE sweep
pip freeze > "$EXTRA_DIR/environment.txt" 2>/dev/null
cp "$HERE/run_all.sh" "$EXTRA_DIR/run_all.sh"
cp "$SCRIPTS_DIR/pusher.py" "$EXTRA_DIR/pusher.py"
cp "$SCRIPTS_DIR/aggregate.py" "$EXTRA_DIR/aggregate.py"
python -c "import torch, torchvision; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'cuda', torch.cuda.is_available())" > "$EXTRA_DIR/torch_versions.txt" 2>&1
nvidia-smi > "$EXTRA_DIR/nvidia_smi.txt" 2>&1 || true

# 3. Run the author's full sweep (backprop x3, sg_same x15, sg_fresh5 x15, sg_fresh10 x15 = 48 runs)
echo "=== SWEEP START $(date -u +%FT%TZ) ===" > /work/sweep_full.log
bash ablations/mse/sweep_sg_lr.sh >> /work/sweep_full.log 2>&1
SWEEP_EXIT=$?
echo "=== SWEEP END $(date -u +%FT%TZ) exit=$SWEEP_EXIT ===" >> /work/sweep_full.log
cp /work/sweep_full.log "$EXTRA_DIR/sweep_full.log"

# 4. Locate the sweep root (newest *_mse_sweep dir)
# NOTE: the author's sweep script derives SWEEP_ROOT from SCRIPT_DIR, so sweeps
# live under ablations/mse/results/, not the experiment root
SWEEP_ROOT=$(ls -dt "$REPO_DIR/ablations/mse/results/"*_mse_sweep 2>/dev/null | head -1)
echo "SWEEP_ROOT=$SWEEP_ROOT" | tee "$EXTRA_DIR/sweep_root.txt"

# 5. Author's summarizer (never fatal — results are already pushed)
if [ -n "$SWEEP_ROOT" ]; then
  python ablations/mse/summarize_sweep.py --sweep-dir "$SWEEP_ROOT" --error sem \
    > /work/summarize.log 2>&1
  echo "SUMMARIZE_EXIT=$?" >> /work/summarize.log
  cp /work/summarize.log "$EXTRA_DIR/summarize.log"
  # 6. Our 5-checkpoint aggregation across all SG learning rates
  python "$SCRIPTS_DIR/aggregate.py" "$SWEEP_ROOT" > /work/aggregate.log 2>&1
  echo "AGGREGATE_EXIT=$?" >> /work/aggregate.log
  cat /work/aggregate.log
fi

# 7. Final forced full push
python "$SCRIPTS_DIR/pusher.py" --once >> /work/pusher.log 2>&1
echo "ALL_DONE $(date -u +%FT%TZ) sweep_exit=$SWEEP_EXIT"
