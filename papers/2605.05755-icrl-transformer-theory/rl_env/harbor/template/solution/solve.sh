#!/bin/bash
# Oracle of the construction task: install the general construction program (solution.py = rl_env/solution/oracle.py)
# as /app/solution.py, then check it on public prompts with the shipped verifier_core.
set -euo pipefail
install -m 0644 /solution/solution.py /app/solution.py
python3 /app/solution.py /app/spec.json /tmp/oracle_out.npz
python3 /app/env/verifier_core.py check /app/spec.json /tmp/oracle_out.npz --seed 1 | head -c 400
echo
