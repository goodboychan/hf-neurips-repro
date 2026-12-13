#!/usr/bin/env bash
# Assemble the Hugging Face Space folder for this paper (no upload).
# Usage: bash scripts/stage_space.sh [OUT_DIR]        (default: local/space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103, static) gets: README.md (front matter + this
# folder's README.md, with links that leave the folder pointed at GitHub), index.html (from hub/index.html), and the
# git-tracked run.sh, results.json (machine-readable results, from scripts/make_results_json.py at the repo root),
# bin/, env/, scripts/, results/ (with results/eval_files/) and logs/, and fonts/ (the page's text
# face, from the repo's fonts/). Card colours follow the overview's rule: verified is ✅, green to blue (8 Dec).
# Fails if a private string (user name, host name, home path), a token or an email address is in a staged file.
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$PAPER/local/space}"
GH="https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2603.20103-fb-spectral-alignment"
rm -rf "$OUT"; mkdir -p "$OUT"

{ printf -- '---\ntitle: "Repro: FB spectral alignment, Four-Rooms (arXiv 2603.20103)"\nsdk: static\nemoji: "✅"\ncolorFrom: green\ncolorTo: blue\nshort_description: "Verified: k=10 reaches 0.90, every k=1 setting at most 0.16"\nlicense: mit\ndatasets:\n- chans/fb-fourrooms-spectral-repro\ntags:\n- neurips2026-repro\n- paper-2603.20103\n---\n\n'
  sed -e "s#](task.md)#](${GH}/task.md)#g" -e "s#](hub/dataset_card.md)#](${GH}/hub/dataset_card.md)#g" \
      -e "s#](hub/index.html)#](${GH}/hub/index.html)#g" "$PAPER/README.md"
} > "$OUT/README.md"
cp "$PAPER/hub/index.html" "$OUT/index.html"
mkdir -p "$OUT/fonts"; cp "$PAPER/../../fonts/ReproSerif-Roman.woff2" "$PAPER/../../fonts/ReproSerif-Italic.woff2" "$PAPER/../../fonts/OFL.txt" "$OUT/fonts/"
cd "$PAPER"
git ls-files run.sh results.json bin env scripts results logs | while read -r f; do
  mkdir -p "$OUT/$(dirname "$f")"; cp -p "$f" "$OUT/$f"
done

bash "$PAPER/scripts/scan_private.sh" "$OUT"
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
