#!/usr/bin/env bash
# Timing runs (task step 3): short runs of the real configuration (10k steps: validation at step 0,
# 2k random-action warmup steps, 8k training steps, validation at step 10k), first one run alone
# (k = 1, then k = 10), then 4 and 8 runs side by side on the GPU (half k = 1, half k = 10).
# Sets ending in _mps run as clients of a private NVIDIA MPS server (./run.sh mps-start/mps-stop).
# Checkpoints go to models_timing/ in the author repo so they never mix with the real runs.
# Logs go to $TIMING_DIR/<set> (default logs/timing). Summarize: python3 scripts/timing_summary.py logs/timing
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TRAIN_STEPS="${TRAIN_STEPS:-10000}" MODELS_DIR=models_timing UNIT_PREFIX=fb2603t START_GAP=1

run_set() {
    local tag="$1"; shift
    export LOG_DIR="${TIMING_DIR:-$PAPER/logs/timing}/$tag"
    if [ -d "$LOG_DIR" ]; then  # a repeated set keeps the earlier logs: <tag>_r2, <tag>_r3, ...
        local i=2; while [ -d "${LOG_DIR}_r$i" ]; do i=$((i + 1)); done; LOG_DIR="${LOG_DIR}_r$i"
    fi
    mkdir -p "$LOG_DIR"
    if [[ "$tag" == *_mps ]]; then export MPS=1; "$PAPER/run.sh" mps-start; else export MPS=0; fi
    python3 "$PAPER/scripts/monitor.py" --out "$LOG_DIR/monitor.tsv" --interval 5 &
    local mon=$!
    "$PAPER/run.sh" queue -j 99 "$@"
    wait "$mon" || true
    [ "$MPS" = 1 ] && "$PAPER/run.sh" mps-stop
    return 0
}

sets="${*:-n1_k1 n1_k10 n4 n8}"
for s in $sets; do
    case "$s" in
        n1_k1)  run_set n1_k1 1:0.95:100:0 ;;
        n1_k10) run_set n1_k10 10:0.95:100:0 ;;
        n4)     run_set n4 1:0.95:100:0 1:0.95:100:1 10:0.95:100:0 10:0.95:100:1 ;;
        n8)     run_set n8 1:0.95:100:{0..3} 10:0.95:100:{0..3} ;;
        n12)    run_set n12 1:0.95:100:{0..5} 10:0.95:100:{0..5} ;;
        n4_mps) run_set n4_mps 1:0.95:100:0 1:0.95:100:1 10:0.95:100:0 10:0.95:100:1 ;;
        n8_mps) run_set n8_mps 1:0.95:100:{0..3} 10:0.95:100:{0..3} ;;
        n12_mps) run_set n12_mps 1:0.95:100:{0..5} 10:0.95:100:{0..5} ;;
        *) echo "unknown set $s" >&2; exit 2 ;;
    esac
done
