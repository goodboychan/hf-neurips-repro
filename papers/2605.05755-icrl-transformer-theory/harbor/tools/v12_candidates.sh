#!/bin/bash
# Task 1.2: run the oracle pipeline (tasks/icrl-table1-hidden-seed/solution/reproduce.py) for
# candidate hidden seeds, PARALLEL seeds at a time (each seed trains SARSA and actor-critic side by
# side), inside the task's agent image. Writes OUTDIR/seed_<N>.json and OUTDIR/run.log.
#   usage (in the image): v12_candidates.sh OUTDIR PARALLEL SEED...
# Local Docker:  docker run --rm --network none --cpus 8 -v <task>/solution:/solution:ro \
#                  -v <tools>:/tools:ro -v <outdir>:/out icrl-v12-env:local /tools/v12_candidates.sh /out 3 <seeds>
# Modal (x86):   tools/v12_modal_candidates.py runs the same script in the same image.
set -euo pipefail
OUT="$1"; PAR="$2"; shift 2
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -u +%FT%TZ) machine $(uname -m), $(grep -m1 -E '^(model name|CPU part)' /proc/cpuinfo | cut -d: -f2- | xargs), $(nproc --all) CPUs on the host"
python3 -c "import platform, numpy, torch; print('python', platform.python_version(), 'torch', torch.__version__, 'numpy', numpy.__version__)"
seeds=("$@")
for ((i = 0; i < ${#seeds[@]}; i += PAR)); do
  batch=("${seeds[@]:i:PAR}")
  t0=$(date +%s)
  pids=()
  for s in "${batch[@]}"; do
    python3 /solution/reproduce.py --seed "$s" --out "$OUT/seed_$s.json" > "$OUT/seed_$s.log" 2>&1 &
    pids+=($!)
  done
  status=0
  for p in "${pids[@]}"; do wait "$p" || status=1; done
  echo "batch ${batch[*]}: $(( $(date +%s) - t0 )) s, status $status"
done
echo "end $(date -u +%FT%TZ)"
