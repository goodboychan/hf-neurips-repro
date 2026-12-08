#!/usr/bin/env bash
# Assemble the Hugging Face Space and Hub dataset folders for this paper (no upload).
# Usage: scripts/stage_hub.sh SPACE_REPO DATASET_REPO [OUT_DIR]
#   e.g. scripts/stage_hub.sh Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209 chans/cvicrl-minigrid-table11-repro
# Writes OUT_DIR/space (static Space: README.md with front matter, index.html, run.sh, modal_app.py, env/, scripts/, results_x86/,
# results/, logs/, task.md, results.json: machine-readable results from scripts/make_results_json.py at the repo root,
# fonts/: the page's text face, from the repo's fonts/) and OUT_DIR/dataset (epoch-15 checkpoints, SHA256SUMS, training metrics,
# evaluator JSON and trace .npz). Text files come from the committed, scrubbed copies in results/ and logs/;
# the checkpoints and .npz files (no paths inside) come from local/. Fails if a private string remains.
set -euo pipefail
PAPER="$(cd "$(dirname "$0")/.." && pwd)"
SPACE="$1"; DATASET="$2"; OUT="${3:-$PAPER/local/hub}"
LOCAL="${LOCAL:-$PAPER/local}"; SEEDS="0 1"; EPOCH=15   # training seeds 0 (2 Dec) and 1 (7 Dec)
TASKS="MiniGrid-SimpleCrossingS9N3-v0 MiniGrid-BlockedUnlockPickup-v0"
rm -rf "$OUT/space" "$OUT/dataset"; mkdir -p "$OUT/space" "$OUT/dataset"

# Space
s="$OUT/space"
{ printf -- '---\ntitle: "Repro: CV-ICRL value-token interventions (arXiv 2509.23209)"\nsdk: static\nemoji: "✅"\ncolorFrom: green\ncolorTo: blue\nshort_description: "Verified (own checkpoints): tampered value token cuts score"\nlicense: mit\nmodels:\n- chans/cvicrl-minigrid-seed0\ndatasets:\n- %s\ntags:\n- neurips2026-repro\n- paper-2509.23209\n---\n\n' "$DATASET"
  cat "$PAPER/README.md"
} > "$s/README.md"
sed "s#__DATASET__#$DATASET#g" "$PAPER/hub/index.html" > "$s/index.html"
mkdir -p "$s/fonts"; cp "$PAPER/../../fonts/ReproSerif-Roman.woff2" "$PAPER/../../fonts/ReproSerif-Italic.woff2" "$PAPER/../../fonts/OFL.txt" "$s/fonts/"
cp -r "$PAPER/run.sh" "$PAPER/modal_app.py" "$PAPER/task.md" "$PAPER/results.json" "$PAPER/env" "$PAPER/scripts" "$PAPER/results" "$PAPER/results_x86" "$PAPER/logs" "$s/"
find "$s" -name __pycache__ -prune -exec rm -rf {} +

# Dataset
d="$OUT/dataset"
sed "s#__SPACE__#$SPACE#g" "$PAPER/hub/dataset_card.md" > "$d/README.md"
for t in $TASKS; do
  for SEED in $SEEDS; do
    mkdir -p "$d/checkpoints/seed$SEED/$t" "$d/train/seed$SEED/$t" "$d/eval/seed$SEED/$t"
    cp "$LOCAL/train/seed$SEED/$t/epoch_$EPOCH.pt" "$d/checkpoints/seed$SEED/$t/"
    cp "$PAPER/results/train/seed$SEED/$t/"*.json "$d/train/seed$SEED/$t/"
    cp "$PAPER/results/eval/seed$SEED/$t/"*.json "$d/eval/seed$SEED/$t/"
    cp "$LOCAL/eval/seed$SEED/$t/"*.npz "$d/eval/seed$SEED/$t/"
  done
  # x86 check of seed 0 (README, Re-running): evaluator JSON from results_x86/, traces from the Modal run's output
  mkdir -p "$d/eval/seed0_x86/$t"
  cp "$PAPER/results_x86/eval/seed0/$t/"*.json "$d/eval/seed0_x86/$t/"
  cp "$LOCAL/x86/full/traces/$t/"*.npz "$d/eval/seed0_x86/$t/"
done
(cd "$d" && find checkpoints -name '*.pt' | sort | xargs sha256sum > checkpoints/SHA256SUMS)

# private-string check over every staged file (binary files included)
pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
if grep -rlaE "$pat" "$OUT/space" "$OUT/dataset"; then echo "private string found in the files above" >&2; exit 1; fi
du -sh "$OUT/space" "$OUT/dataset"
echo "staged: $OUT/space ($SPACE), $OUT/dataset ($DATASET)"
