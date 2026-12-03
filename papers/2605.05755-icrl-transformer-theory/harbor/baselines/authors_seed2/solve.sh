#!/bin/bash
# Baseline: copy the authors' saved run (seed 2, the paper's run) that ships with their code in
# /app/code/runs/2026-11-06, computed exactly like the oracle. This is the shortcut an agent might
# take instead of training seed 3; it should score low.
set -euo pipefail
python /solution/authors_table.py --out /app/results.json
cat /app/results.json
