#!/usr/bin/env bash
# Launch one local GPU job under the repo's "Local GPU memory" rules (see CLAUDE.md):
#   - its own systemd user unit, so an OOM kill stays inside that unit;
#   - CUDA memory capped with tools/gpu_cap.py (GPU_GB, default 40);
#   - host RAM capped with the unit's MemoryMax (HOST_GB, default 24), no swap;
#   - torch.compile compiles in-process (no compile worker subprocesses);
#   - a watchdog unit that logs memory to <log>.mem.csv and stops the job if
#     MemAvailable < MIN_AVAIL_GB (default 20).
# The job runs from the author repo root with the paper venv. Python args are passed as-is.
# Usage: scripts/local_launch.sh <name> <log> <script.py> [args...]
#   unit name: qbarrier-<name>; follow with: systemctl --user status qbarrier-<name>
set -euo pipefail
PAPER="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$PAPER/../.." && pwd)"
EXT="$PAPER/external/q-barrier"
PY="${PY:-$PAPER/.venv/bin/python}"
GPU_GB="${GPU_GB:-40}"; HOST_GB="${HOST_GB:-24}"; MIN_AVAIL_GB="${MIN_AVAIL_GB:-20}"
NAME="$1"; LOG="$(realpath -m "$2")"; shift 2
UNIT="qbarrier-$NAME"
mkdir -p "$(dirname "$LOG")"

avail_gb=$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)
need_gb=$((GPU_GB + HOST_GB + MIN_AVAIL_GB))
if [ "$avail_gb" -lt "$need_gb" ]; then
  echo "local_launch: only ${avail_gb} GiB available, need ${need_gb} (GPU ${GPU_GB} + host ${HOST_GB} + reserve ${MIN_AVAIL_GB})" >&2
  exit 1
fi

cd "$EXT"
systemd-run --user --unit="$UNIT" --same-dir --collect --quiet \
  -p MemoryMax="${HOST_GB}G" -p MemorySwapMax=0 \
  --setenv=PYTHONPATH="$EXT" --setenv=PYTHONUNBUFFERED=1 \
  --setenv=TORCHINDUCTOR_COMPILE_THREADS=1 --setenv=JOBLOG="$LOG" \
  /bin/bash -c 'echo "### start $(date -u +%FT%TZ)"  >"$JOBLOG"; "$@" >>"$JOBLOG" 2>&1; rc=$?; echo "### exit $rc $(date -u +%FT%TZ)" >>"$JOBLOG"; exit $rc' \
  _ "$PY" "$REPO/tools/gpu_cap.py" --gb "$GPU_GB" "$@"
systemd-run --user --unit="$UNIT-watchdog" --collect --quiet \
  /bin/bash "$PAPER/scripts/mem_watchdog.sh" "$UNIT" "$LOG.mem.csv" "$MIN_AVAIL_GB"
echo "started $UNIT (GPU cap ${GPU_GB} GiB, host cap ${HOST_GB} GiB) -> $LOG"
