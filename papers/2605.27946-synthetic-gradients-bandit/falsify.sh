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
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# `quick` rewrites results/modal/<sweep>_report.md (quick_cpu2 by default): keep the committed report.
cp results/modal/quick_cpu2_report.md "$tmp/committed_report.md"
modal run modal_app.py::quick "$@" | tee "$tmp/console.txt"
python3 scripts/check_rerun.py "$tmp/console.txt" --reference "$tmp/committed_report.md"
