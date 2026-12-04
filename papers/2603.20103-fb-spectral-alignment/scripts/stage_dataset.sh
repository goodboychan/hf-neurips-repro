#!/usr/bin/env bash
# Assemble the Hub dataset folder (chans/fb-fourrooms-spectral-repro) for this paper (no upload).
# Usage: bash scripts/stage_dataset.sh [OUT_DIR]      (default: local/dataset)
# Contents: README.md (hub/dataset_card.md); for every finished run (logs/train, STATUS=ok) its folder under
# models/FBRL/RoomsEnv/ with model_top_1.zip and last_1000000.zip (hard links into the author repo's checkpoints
# where possible), config.yaml and the evaluation npz files; results/ (tables and figures); SHA256SUMS.
# Fails if a run's files are missing or a private string, token or email address is found.
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AUTHOR="$PAPER/external/spectral_alignment"
OUT="${1:-$PAPER/local/dataset}"
rm -rf "$OUT"; mkdir -p "$OUT/results"
cp "$PAPER/hub/dataset_card.md" "$OUT/README.md"

n=0
while read -r d; do
  [ -n "$d" ] || continue
  mkdir -p "$OUT/$d"
  for f in model_top_1.zip last_1000000.zip; do
    [ -f "$AUTHOR/$d/$f" ] || { echo "missing $d/$f" >&2; exit 1; }
    ln "$AUTHOR/$d/$f" "$OUT/$d/$f" 2>/dev/null || cp -p "$AUTHOR/$d/$f" "$OUT/$d/$f"
  done
  for f in config.yaml evaluations.npz test_evaluations__model_top_1.npz test_evaluations__last_1000000.npz; do
    [ -f "$PAPER/results/eval_files/$d/$f" ] || { echo "missing results/eval_files/$d/$f" >&2; exit 1; }
    cp -p "$PAPER/results/eval_files/$d/$f" "$OUT/$d/$f"
  done
  n=$((n + 1))
done < <(grep -h "STATUS=ok" "$PAPER"/logs/train/*.log | sed -E 's/.*RUN_DIR=([^ ]*) STATUS=ok.*/\1/')

cd "$PAPER/results"
cp -p results.md summary.csv per_seed.csv figure4_reproduction.png figure4_reproduction.pdf validation_curves.png "$OUT/results/"
(cd "$OUT" && find models results -type f | sort | xargs sha256sum > SHA256SUMS)

bash "$PAPER/scripts/scan_private.sh" "$OUT"
echo "staged: ${OUT#"$PAPER"/} ($n runs, $(find "$OUT" -type f | wc -l) files, $(du -shL "$OUT" | cut -f1))"
