#!/usr/bin/env bash
# Stages for a rented multi-GPU Linux node (x86 or aarch64), run from this paper's folder:
#
#   bash scripts/node.sh setup              install the pinned env (~5 min), record the node in logs/env/
#   bash scripts/node.sh timing             ~20 min on GPU 0: one run alone (k=1, k=10), then 4 and 8 runs
#                                           side by side under MPS; prints s/step and projected hours
#   bash scripts/node.sh train [PER_GPU]    all 35 runs of groups A, B, C at once, PER_GPU runs per GPU
#                                           (default 5) as MPS clients; waits until all have finished
#   bash scripts/node.sh evaluate           50-episode tests of model_top_1 and the last checkpoint, then
#                                           tables, falsification rule and figure (results/)
#   bash scripts/node.sh pack               fb2603-node.tgz with logs/, results/ and the checkpoints
#
# Long stages should survive a dropped SSH session:
#   nohup bash scripts/node.sh train 5 > logs/node_train.out 2>&1 &
# Without MPS (if the timing shows it does not help): MPS=0 bash scripts/node.sh train 1
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PAPER"
NGPU="$(nvidia-smi -L 2>/dev/null | wc -l)"
GPUS="$(seq -s, 0 $((NGPU - 1)))"
export MPS="${MPS:-1}"

case "${1:-}" in
    setup)
        ./run.sh setup
        echo "GPUs: $NGPU. Next: bash scripts/node.sh timing"
        ;;
    timing)
        tdir="logs/timing_node_$(uname -m)_$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr -c 'A-Za-z0-9\n' '-' | tr -s '-' | sed 's/-$//')"
        TIMING_DIR="$PAPER/$tdir" bash scripts/timing.sh n1_k1 n1_k10 n4_mps n8_mps
        python3 scripts/timing_summary.py "$tdir" | tee "results/$(basename "$tdir").md"
        cat <<EOF
Projected wall time for all 35 runs with P runs per GPU: ceil(35 / (P x $NGPU)) x (hours per run at that
concurrency, from the n4_mps / n8_mps rows: 4 or 8 runs on one GPU). Next: bash scripts/node.sh train P
EOF
        ;;
    train)
        per_gpu="${2:-5}"
        [ "$MPS" = 1 ] && ./run.sh mps-start
        ./run.sh queue -j $((per_gpu * NGPU)) --gpus "$GPUS" $(./run.sh runs A B C)
        echo "Next: bash scripts/node.sh evaluate"
        ;;
    evaluate)
        [ "$MPS" = 1 ] && ./run.sh mps-start
        ./run.sh evaluate -j $((2 * NGPU)) --gpus "$GPUS"
        ./run.sh analyze
        echo "Next: bash scripts/node.sh pack"
        ;;
    pack)
        tar czf fb2603-node.tgz logs results -C external/spectral_alignment models
        ls -lh fb2603-node.tgz
        echo "Copy fb2603-node.tgz back and extract it in the paper folder (models/ goes into external/spectral_alignment/)."
        ;;
    *)
        sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
        exit 2
        ;;
esac
