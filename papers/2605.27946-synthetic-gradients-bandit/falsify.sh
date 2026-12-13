#!/bin/bash
# Short check of the Table 4 reward claim of arXiv 2605.27946 on Modal.
#
# Runs the authors' ablations/mse/train.py (jackyzyb/sgprop @ fb5c6e6, Table 4 sweep arguments)
# for backprop and same-batch sgprop (sg_same) at one SG learning rate, seeds 0-9, one Modal CPU
# container per run (1 core, 2 threads), then prints the per-step paired gap table with 95%
# intervals and the claim's own check (sgprop higher than backprop by more than the combined SEMs
# at steps 400-1000). The SG lr defaults to the one the 40-seed analysis selected on seeds 0-9.
# At the end, scripts/check_rerun.py compares the printed report with the committed
# results/modal/quick_cpu2_report.md and prints PASS or DIFF (exit status 1 on DIFF).
#
# Needs: the Modal CLI, authenticated (`pip install modal==1.7.0 && modal setup`), and python3.
# Usage: bash falsify.sh [extra args for the quick entry point, e.g. --sweep <new name> to run the
#        20 runs again on an account that already has them, or --sg-lr 1e-5 --seeds 0-19; the
#        PASS/DIFF check compares with the committed run, so other settings give DIFF]
#
# Without a Modal account: it stops with exit status 2 and names the two checks that need none (re-run level a, and
# scripts/cpu_parity.sh on an x86 CPU). A local copy of these 20 runs is not offered: on an ARM CPU the runs take
# another path from step 1 on and differ from the committed x86 rows by up to 0.13 in reward (README, "x86 vs ARM CPU").
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if ! command -v modal >/dev/null 2>&1; then
  cat >&2 <<'EOF'
falsify.sh runs on Modal: it needs the Modal CLI, signed in (pip install modal==1.7.0 && modal setup).
Without a Modal account, from this folder:
  python scripts/recompute_from_csv.py   about 2 s on any CPU (re-run level a): recomputes the gap table, the
                                         claim's check, the 3-seed subsets and the MSE tables from the committed
                                         per-run CSV files and compares every output with the committed copy
  bash scripts/cpu_parity.sh             about 6.5 min on an x86 CPU: reruns seed 0 (backprop and sgprop) with
                                         the authors' code and compares reward and gradient MSE with the
                                         committed rows
EOF
  exit 2
fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# `quick` rewrites results/modal/<sweep>_report.md (quick_cpu2 by default): keep the committed report.
cp results/modal/quick_cpu2_report.md "$tmp/committed_report.md"
modal run modal_app.py::quick "$@" | tee "$tmp/console.txt"
python3 scripts/check_rerun.py "$tmp/console.txt" --reference "$tmp/committed_report.md"
