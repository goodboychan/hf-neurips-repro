#!/bin/bash
# one job per line: name|extra args
cd /root/sgprop/exp-mnist-bandit
. /root/venv/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=/root/runs
mkdir -p $OUT
job() {
  name="$1"; shift
  [ -f "$OUT/$name/done" ] && return 0
  s=$(date +%s)
  python ablations/mse/train.py "$@" --device auto --gradient-validation-size 256 --reward-eval-size 4000 \
     --policy-entropy-coef 0.01 --policy-lr 0.001 --output-dir "$OUT/$name" > "$OUT/$name.log" 2>&1
  rc=$?
  echo "$name rc=$rc wall=$(( $(date +%s)-s ))s" >> $OUT/progress.txt
  [ $rc = 0 ] && touch "$OUT/$name/done"
}
export -f job; export OUT
cat /root/jobs.txt | xargs -P 4 -I{} bash -c 'job {}'
echo ALL_DONE >> $OUT/progress.txt
