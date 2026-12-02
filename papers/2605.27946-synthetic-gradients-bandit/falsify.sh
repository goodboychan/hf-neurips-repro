#!/bin/bash
# Short check of the Table 4 reward claim of arXiv 2605.27946 on Modal.
#
# Runs the authors' ablations/mse/train.py (jackyzyb/sgprop @ fb5c6e6, Table 4 sweep arguments)
# for backprop and same-batch sgprop (sg_same) at one SG learning rate, seeds 0-9, one Modal CPU
# container per run (1 core, 2 threads), then prints the per-step paired gap table with 95%
# intervals and the claim's own check (sgprop higher than backprop by more than the combined SEMs
# at steps 400-1000). The SG lr defaults to the one the 40-seed analysis selected on seeds 0-9.
#
# Needs: the Modal CLI, authenticated (`pip install modal && modal setup`).
# Usage: bash falsify.sh [extra args for the quick entry point, e.g. --sg-lr 1e-5 --seeds 0-19]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
modal run modal_app.py::quick "$@"
