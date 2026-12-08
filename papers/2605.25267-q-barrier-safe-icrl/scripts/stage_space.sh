#!/usr/bin/env bash
# Assemble the Hugging Face Space folder for this paper (no upload).
# Usage: bash scripts/stage_space.sh [OUT_DIR]        (default: local/space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-repro-2605.25267, static) gets: README.md (front matter +
# this folder's README.md), index.html (from hub/index.html), run.sh, modal_app.py, results.json (machine-readable
# results, from scripts/make_results_json.py at the repo root), env/, scripts/, results/
# and logs/, i.e. the files tracked in git for this folder, with hub/ served as index.html only, and fonts/ (the
# page's text face, from the repo's fonts/).
# Written on 3 Dec 2026 (the earlier uploads were assembled by hand); the front matter is the one on the Space,
# plus `license: mit` (found by a quality check, 3 Dec).
# Fails if a private string (user name, host name, home path, Modal workspace name) is found in a staged file.
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$PAPER/local/space}"
rm -rf "$OUT"; mkdir -p "$OUT"

{ printf -- '---\ntitle: "Repro: Q-Barrier SafeDarkRoom (arXiv 2605.25267)"\nsdk: static\nemoji: "⚖️"\ncolorFrom: yellow\ncolorTo: gray\nshort_description: "Inconclusive: lower cost, no higher return at 130 epochs"\nlicense: mit\ndatasets:\n- chans/qbarrier-safedarkroom-repro\ntags:\n- neurips2026-repro\n- paper-2605.25267\n---\n\n'
  cat "$PAPER/README.md"
} > "$OUT/README.md"
cp "$PAPER/hub/index.html" "$OUT/index.html"
mkdir -p "$OUT/fonts"; cp "$PAPER/../../fonts/ReproSerif-Roman.woff2" "$PAPER/../../fonts/ReproSerif-Italic.woff2" "$PAPER/../../fonts/OFL.txt" "$OUT/fonts/"
cd "$PAPER"
git ls-files run.sh modal_app.py results.json env scripts results logs | while read -r f; do
  mkdir -p "$OUT/$(dirname "$f")"; cp "$f" "$OUT/$f"
done

WS="$(modal profile current 2>/dev/null || true)"
pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
[ -n "$WS" ] && pat="$pat|$WS"
if grep -rlaE "$pat" "$OUT"; then echo "private string found in the files above" >&2; exit 1; fi
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
