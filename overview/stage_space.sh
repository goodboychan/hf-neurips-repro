#!/usr/bin/env bash
# Assemble the Hugging Face Space folder of the overview page (no upload).
# Usage: bash overview/stage_space.sh [OUT_DIR]        (default: local/overview-space, gitignored)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-repro-overview, static) gets the git-tracked files of overview/:
# README.md (the card, written by build_overview.py), index.html, data.json, the three scripts, logs/ and fonts/
# (the page's text face, from the repo's fonts/).
# Before copying it rebuilds the page and stops if the build changes a tracked file (the page must be the one
# committed). Fails if a private string (user name, host name, home path), a token or an email address is in a
# staged file: the scan of papers/2603.20103-fb-spectral-alignment/scripts/scan_private.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
OUT="${1:-$ROOT/local/overview-space}"

cd "$ROOT"
python3 overview/build_overview.py > /dev/null
if ! git diff --quiet -- overview/; then
  git diff --stat -- overview/ >&2
  echo "build_overview.py changed tracked files: commit the rebuilt page first" >&2; exit 1
fi

rm -rf "$OUT"; mkdir -p "$OUT"
git ls-files overview/ | grep -v '^overview/stage_space.sh$' | while read -r f; do
  rel="${f#overview/}"; mkdir -p "$OUT/$(dirname "$rel")"; cp -p "$f" "$OUT/$rel"
done
cp -p overview/stage_space.sh "$OUT/stage_space.sh"
mkdir -p "$OUT/fonts"; cp -p fonts/ReproSerif-Roman.woff2 fonts/ReproSerif-Italic.woff2 fonts/OFL.txt "$OUT/fonts/"

# private-string scan (as scripts/scan_private.sh of 2603.20103)
private="$(id -un)|$(hostname)|$(dirname "$HOME")/"
tokens='hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}'
email='[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
bad=0
if grep -rlaE "$private|$tokens" "$OUT"; then echo "private string or token in the files above" >&2; bad=1; fi
hits="$(grep -rhoIE "$email" "$OUT" | sort -u || true)"
if [ -n "$hits" ]; then echo "email-like strings: $hits" >&2; bad=1; fi
[ "$bad" = 0 ] || exit 1
echo "scan: no private strings, tokens or email addresses in $(find "$OUT" -type f | wc -l) files"
echo "staged: ${OUT#"$ROOT"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
