#!/usr/bin/env bash
# Assemble the Hugging Face Space folder of the seed explorer (no upload).
# Usage: bash explorer/stage_space.sh [OUT_DIR]        (default: local/explorer_space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946, Gradio) gets the explorer files
# (README.md is the Space card), the test log, and copies of the committed files the app and the test read:
# scripts/analysis_seeds.py, scripts/lead_policy_lr.py and scripts/mse_baseline.py (definitions), the per-run rows and
# analysis outputs of the two 40-seed sweeps, the README figure's values, and the per-run file and summary of the
# zero-estimator analysis (results/mse_baseline/). core.py finds them next to itself on the Space and one folder
# up in the repo, so the paths inside are the same.
# Fails if a private string (user name, host name, home path) is found in a staged file.
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXP="$PAPER/explorer"
OUT="${1:-$PAPER/local/explorer_space}"
rm -rf "$OUT"; mkdir -p "$OUT/logs" "$OUT/scripts" "$OUT/results/figures" "$OUT/results/mse_baseline"

cp "$EXP/app.py" "$EXP/core.py" "$EXP/test_explorer.py" "$EXP/requirements.txt" "$EXP/requirements.lock.txt" \
   "$EXP/README.md" "$OUT/"
cp "$EXP/logs/test_explorer.log" "$OUT/logs/"
cp "$PAPER/scripts/analysis_seeds.py" "$PAPER/scripts/lead_policy_lr.py" "$PAPER/scripts/mse_baseline.py" "$OUT/scripts/"
for d in seeds_cpu2 seeds_cpu2_plr3e-3; do
  mkdir -p "$OUT/results/modal/$d/analysis"
  cp "$PAPER/results/modal/$d/analysis/"{runs_long.csv,subsets.json,primary_test.csv} "$OUT/results/modal/$d/analysis/"
done
cp "$PAPER/results/modal/seeds_cpu2/analysis/report.md" "$OUT/results/modal/seeds_cpu2/analysis/"
cp "$PAPER/results/modal/seeds_cpu2_plr3e-3/analysis/lead_decision.md" "$OUT/results/modal/seeds_cpu2_plr3e-3/analysis/"
cp "$PAPER/results/figures/gap_vs_paper.csv" "$OUT/results/figures/"
cp "$PAPER/results/mse_baseline/"{seeds_cpu2_overall.csv,summary.csv} "$OUT/results/mse_baseline/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
if grep -rlaE "$pat" "$OUT"; then echo "private string found in the files above" >&2; exit 1; fi
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
