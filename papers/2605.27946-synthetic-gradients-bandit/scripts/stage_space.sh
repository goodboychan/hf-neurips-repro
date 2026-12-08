#!/usr/bin/env bash
# Assemble the Hugging Face Space folder for this paper (no upload).
# Usage: bash scripts/stage_space.sh [OUT_DIR]        (default: local/space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946, static) gets: README.md (front matter + this folder's
# README.md), index.html (from hub/), the entry points (modal_app.py, falsify.sh, setup.sh,
# run_all.sh), results.json (machine-readable results, from scripts/make_results_json.py at the repo root), env/,
# scripts/, tasks/, results/, logs/ and fonts/ (the page's text face, from the repo's fonts/). hub/ is not copied: its page is index.html,
# and the earlier Space card stays in the GitHub repo (a quality check on 3 Dec found a second
# hub/index.html on the Space; the upload after it deleted hub/ there). The 48 per-run logs of the HF
# sweep (logs/<variant>_seed<s>_<lr>.log) are only on the Space and are kept there by the upload.
# Fails if a private string (user name, host name, home path) is found in a staged file.
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$PAPER/local/space}"
rm -rf "$OUT"; mkdir -p "$OUT"

{ printf -- '---\ntitle: "Repro: sgprop MNIST-bandit Table 4 (arXiv 2605.27946)"\nsdk: static\nemoji: "❌"\ncolorFrom: red\ncolorTo: pink\nshort_description: "Falsified: Table 4 reward gap not reached over 40 seeds"\nlicense: mit\ndatasets:\n- chans/sgprop-mnist-bandit-repro\ntags:\n- neurips2026-repro\n- paper-2605.27946\n---\n\n'
  cat "$PAPER/README.md"
} > "$OUT/README.md"
cp "$PAPER/hub/index.html" "$OUT/index.html"
mkdir -p "$OUT/fonts"; cp "$PAPER/../../fonts/ReproSerif-Roman.woff2" "$PAPER/../../fonts/ReproSerif-Italic.woff2" "$PAPER/../../fonts/OFL.txt" "$OUT/fonts/"
cp "$PAPER/modal_app.py" "$PAPER/falsify.sh" "$PAPER/setup.sh" "$PAPER/run_all.sh" "$PAPER/results.json" "$OUT/"
cp -r "$PAPER/env" "$PAPER/scripts" "$PAPER/tasks" "$PAPER/results" "$PAPER/logs" "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
if grep -rlaE "$pat" "$OUT"; then echo "private string found in the files above" >&2; exit 1; fi
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
