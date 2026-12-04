#!/usr/bin/env bash
# Basis for the v_0 tolerance of the x86 check (README, x86 check): the first raw value prediction v_0 of each
# of the 20 streams, computed on the CPU (float32, GPU hidden) with the author evaluator for one step, against
# the reported traces (our GPU run). The model sees the same first observation and context in both, so the
# difference is numerical only.
# Usage: scripts/v0_cpu_check.sh OUT_DIR [OURS_TRACES]   (OURS_TRACES default local/eval/seed0)
# Needs the epoch-15 checkpoints in local/train/seed0 (training or STAGES=fetch ./run.sh).
set -euo pipefail
PAPER="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$1"; OURS="${2:-$PAPER/local/eval/seed0}"
mkdir -p "$OUT"
for t in MiniGrid-SimpleCrossingS9N3-v0 MiniGrid-BlockedUnlockPickup-v0; do
  rm -f "$OUT/$t.json" "$OUT/$t.npz"
  (cd "$PAPER/external/CV-ICRL" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONPATH=. "$PAPER/.venv/bin/python" \
    eval_cv_minigrid.py --checkpoint "$PAPER/local/train/seed0/$t/epoch_15.pt" --eval-env "$t" --condition normal \
    --num-envs 20 --num-steps 1 --seed-start 0 --torch-seed 0 --H 400 --embd 256 --layer 4 --head 4 --device cpu \
    --output-json "$OUT/$t.json" --trace-npz "$OUT/$t.npz" > "$OUT/$t.log" 2>&1)
done
"$PAPER/.venv/bin/python" - "$OUT" "$OURS" <<'EOF'
import sys
import numpy as np
import torch
out, ours = sys.argv[1:3]
print("torch", torch.__version__, "on the CPU, float32; ours: the reported GPU traces")
for t in ["MiniGrid-SimpleCrossingS9N3-v0", "MiniGrid-BlockedUnlockPickup-v0"]:
    c = np.load(f"{out}/{t}.npz")["raw_predictions"][0].astype(np.float64)
    g = np.load(f"{ours}/{t}/normal.npz")["raw_predictions"][0].astype(np.float64)
    d = np.abs(c - g)
    print(f"{t}: v_0 mean {g.mean():.4f}, range {g.min():.4f}-{g.max():.4f}; |CPU - GPU| max {d.max():.3g}, "
          f"mean {d.mean():.3g}, bit-identical streams {int((d == 0).sum())} of 20")
EOF
