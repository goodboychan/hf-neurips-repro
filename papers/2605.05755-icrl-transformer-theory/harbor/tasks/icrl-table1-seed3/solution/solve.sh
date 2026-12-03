#!/bin/bash
# Oracle: the reproduction's pipeline at seed 3. Trains SARSA and actor-critic with the authors'
# default configuration (train.py, unchanged, single-threaded as in its default --threads 1), the
# two runs side by side, then computes the 32 numbers in float64 from the saved checkpoints.
set -euo pipefail
SEED="${SEED:-3}"  # the task asks for seed 3; other values are used only by baselines/

# As in the reproduction's run_all.py: BLAS libraries single-threaded too.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

echo "machine: $(uname -m), $(grep -m1 -E '^(model name|CPU part)' /proc/cpuinfo | cut -d: -f2- | xargs), $(nproc --all) CPUs on the host"
python -c "import platform, numpy, torch; print('python', platform.python_version(), 'torch', torch.__version__, 'numpy', numpy.__version__)"

WORK=/app/oracle_runs
rm -rf "$WORK"
mkdir -p "$WORK"
cd /app/code

start=$(date +%s)
pids=()
for algo in sarsa ac; do
  python train.py "$algo" --seed "$SEED" --threads 1 --out "$WORK/${algo}_seed${SEED}" > "$WORK/train_${algo}.log" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
for algo in sarsa ac; do
  echo "--- train.py $algo (last lines)"
  tail -n 3 "$WORK/train_${algo}.log"
done
if [ "$status" -ne 0 ]; then
  echo "a training run failed" >&2
  exit 1
fi
echo "training wall time: $(( $(date +%s) - start )) s"

python /solution/table.py --runs "$WORK" --seed "$SEED" --out /app/results.json
cat /app/results.json
