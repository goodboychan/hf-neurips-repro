#!/bin/bash
# Oracle for task 1.2: install the pipeline as /app/reproduce.py (the only file the verifier takes),
# then run it once for seed 3 as a self-check: its 32 numbers must equal the 1.1 reference
# (tasks/icrl-table1-seed3, x86 run) within the 1.1 tolerances. The seed-3 run is not graded.
# ORACLE_SKIP_SELFCHECK=1 skips it (used by baselines that only need the script installed).
set -euo pipefail

install -m 0755 /solution/reproduce.py /app/reproduce.py
echo "installed /app/reproduce.py ($(sha256sum /app/reproduce.py | cut -c1-12))"

if [ "${ORACLE_SKIP_SELFCHECK:-0}" = 1 ]; then
  exit 0
fi

echo "machine: $(uname -m), $(grep -m1 -E '^(model name|CPU part)' /proc/cpuinfo | cut -d: -f2- | xargs), $(nproc --all) CPUs on the host"
python3 -c "import platform, numpy, torch; print('python', platform.python_version(), 'torch', torch.__version__, 'numpy', numpy.__version__)"

start=$(date +%s)
python3 /app/reproduce.py --seed 3 --out /app/oracle_seed3.json
echo "seed-3 self-check run: $(( $(date +%s) - start )) s"

python3 - <<'EOF'
import json
got = json.load(open("/app/oracle_seed3.json"))
ref = json.load(open("/solution/seed3_reference_v11.json"))
worst = {"cos": 0.0, "scale": 0.0}
for algo in ("sarsa", "ac"):
    for K, row in ref[algo].items():
        for q, v in row.items():
            kind = q.split("_")[0]
            worst[kind] = max(worst[kind], abs(got[algo][K][q] - v))
print(f"seed 3 vs the 1.1 reference: largest difference {worst['cos']:.1e} (cos), {worst['scale']:.1e} (scale)")
assert worst["cos"] <= 1e-6 and worst["scale"] <= 1e-4, "oracle self-check failed"
EOF
