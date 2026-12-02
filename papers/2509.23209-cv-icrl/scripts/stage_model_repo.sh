#!/usr/bin/env bash
# Assemble the checkpoint model repo for this paper (no upload).
# Usage: scripts/stage_model_repo.sh MODEL_REPO SPACE_REPO DATASET_REPO [EXPLAINER_SPACE] [OUT_DIR]
#   e.g. scripts/stage_model_repo.sh chans/cvicrl-minigrid-seed0 Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209 \
#          chans/cvicrl-minigrid-table11-repro Neurips-2026-MLIntern-Repro/cvicrl-explainer
# Writes OUT_DIR (default local/hub/model): <task>/epoch_15.pt for both tasks, SHA256SUMS and README.md (the
# model card, rendered by scripts/make_model_card.py from the committed result files). Fails if a
# checkpoint's SHA-256 differs from the one every evaluation arm used (results/eval/seed0/*.json) or
# if a private string remains. DRAFT=1 renders the card before results/model_card_test.json exists.
set -euo pipefail
PAPER="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="$1"; SPACE="$2"; DATASET="$3"; EXPLAINER="${4:-}"; OUT="${5:-$PAPER/local/hub/model}"
LOCAL="${LOCAL:-$PAPER/local}"; PY="${PY:-$PAPER/.venv/bin/python}"
TASKS="MiniGrid-SimpleCrossingS9N3-v0 MiniGrid-BlockedUnlockPickup-v0"
rm -rf "$OUT"; mkdir -p "$OUT"
for t in $TASKS; do
  mkdir -p "$OUT/$t"
  cp "$LOCAL/train/seed0/$t/epoch_15.pt" "$OUT/$t/epoch_15.pt"
  want=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['checkpoint_sha256'])" \
    "$PAPER/results/eval/seed0/$t/normal.json")
  got=$(sha256sum "$OUT/$t/epoch_15.pt" | cut -d' ' -f1)
  [ "$want" = "$got" ] || { echo "SHA-256 mismatch for $t: $got != $want" >&2; exit 1; }
done
(cd "$OUT" && find . -name '*.pt' | sed 's#^\./##' | sort | xargs sha256sum > SHA256SUMS)
args=("$OUT/README.md" --model "$MODEL" --space "$SPACE" --dataset "$DATASET")
[ -n "$EXPLAINER" ] && args+=(--explainer "$EXPLAINER")
[ "${DRAFT:-0}" = 1 ] && args+=(--draft)
OMP_NUM_THREADS=4 "$PY" "$PAPER/scripts/make_model_card.py" "${args[@]}"
pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
if grep -rlaE "$pat" "$OUT"; then echo "private string found in the files above" >&2; exit 1; fi
cat "$OUT/SHA256SUMS"; du -sh "$OUT"
echo "staged: $OUT ($MODEL)"
