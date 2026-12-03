#!/bin/bash
# CPU parity check without Modal: two runs of the 40-seed sweep (seed 0, backprop and sg_same at
# SG lr 3e-5) with the arguments modal_app.py passes, then a comparison of reward and gradient MSE at
# steps 200-1000 with results/modal/seeds_cpu2/analysis/runs_long.csv. About 6.5 min on an 8-vCPU
# x86 VM (the two runs side by side, 2 threads each); peak RSS about 3.8 GB per run.
# Other x86 CPUs agreed with the committed rows to about 1e-7 (the clean-room VM: 3.05e-8).
# Run it on x86: the committed rows come from x86 CPUs, and on an ARM (aarch64) CPU the runs follow
# another path from step 1 on (README, "x86 vs ARM CPU"). On our aarch64 machine the script reproduces
# our earlier aarch64 runs to about 1e-7 but differs from the x86 rows by up to 0.13 in reward.
#
# Usage: PYTHON=<python with env/requirements.txt and torch 2.5.1> bash scripts/cpu_parity.sh
# Install env/requirements.txt in a virtual environment first, e.g.
#   pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
#   pip install -r env/requirements.txt
# The CUDA wheels run on a CPU-only machine (--device auto picks the CPU there). The author repo is
# cloned at the pinned commit into external/sgprop if it is not there yet, and MNIST is downloaded once
# before the runs start (two runs downloading at once can corrupt it).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the paper folder
PYTHON="${PYTHON:-python}"
COMMIT=fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c
cd "$HERE"  # relative paths keep absolute local paths out of the output
SG="external/sgprop"
EXP="$SG/exp-mnist-bandit"
OUT="local/cpu_parity"

if [ ! -d "$SG/.git" ]; then
  git clone -q https://github.com/jackyzyb/sgprop "$SG"
fi
git -C "$SG" checkout -q "$COMMIT"
echo "author code: $(git -C "$SG" rev-parse HEAD)"
"$PYTHON" - "$EXP/data" <<'EOF'
import sys, torchvision
for train in (True, False):
    torchvision.datasets.MNIST(sys.argv[1], train=train, download=True)
EOF

# COMMON and POLICY_LR in modal_app.py; the working directory is exp-mnist-bandit, as in train_run
common=(--seed 0 --device auto --gradient-validation-size 256 --reward-eval-size 4000
        --policy-entropy-coef 0.01 --policy-lr 0.001)
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
run() {  # name, extra arguments
  local name=$1 rc=0; shift
  ( cd "$EXP" && "$PYTHON" ablations/mse/train.py "$@" "${common[@]}" \
      --output-dir "$HERE/$OUT/$name" > "$HERE/$OUT/$name.log" 2>&1 ) || rc=$?
  echo "$name: exit $rc (log: $OUT/$name.log)"
  return "$rc"
}
start=$(date +%s)
run backprop --variant backprop &
p1=$!
run sg_same_3e-5 --variant sg_same --sg-lr 3e-5 --same-batch-sg-steps 2 &
p2=$!
rc=0
wait "$p1" || rc=1
wait "$p2" || rc=1
echo "wall time: $(( $(date +%s) - start )) s"
[ "$rc" = 0 ] || { echo "a run failed; see the logs above" >&2; exit 1; }

"$PYTHON" - "$OUT" <<'EOF'
import sys
import pandas as pd
out = sys.argv[1]
ref = pd.read_csv("results/modal/seeds_cpu2/analysis/runs_long.csv", dtype={"sg_lr": str})
worst = {"reward": 0.0, "mse": 0.0}
print(f"{'run':<16}{'step':>6}{'reward (repo)':>16}{'reward (here)':>16}{'mse (repo)':>14}{'mse (here)':>14}")
for name, variant, lr, est in (("backprop", "backprop", "none", "backprop"),
                               ("sg_same_3e-5", "sg_same", "3e-5", "sgprop")):
    ev = pd.read_csv(f"{out}/{name}/evaluations.csv")
    for step in (200, 400, 600, 800, 1000):
        r = ref[(ref.variant == variant) & (ref.sg_lr == lr) & (ref.seed == 0) & (ref.step == step)].iloc[0]
        at = ev[ev.step == step]
        reward = float(at.eval_reward.iloc[0])
        mse = float(at[(at.scope == "overall") & (at.estimator == est)].mean_squared_l2_error.iloc[0])
        worst["reward"] = max(worst["reward"], abs(reward - r.reward))
        worst["mse"] = max(worst["mse"], abs(mse - r.mse))
        print(f"{name:<16}{step:>6}{r.reward:>16.10f}{reward:>16.10f}{r.mse:>14.10f}{mse:>14.10f}")
print(f"largest absolute difference: reward {worst['reward']:.3g}, mse {worst['mse']:.3g}")
import platform
if platform.machine().lower() not in ("x86_64", "amd64"):
    print(f"note: this is a {platform.machine()} CPU; the committed rows come from x86 CPUs (see the script header)")
EOF
