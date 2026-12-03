#!/usr/bin/env bash
# Assemble the Hugging Face Space folder of the workflow app (no upload).
# Usage: bash workflow_app/stage_space.sh [OUT_DIR]        (default: local/workflow_space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755, sdk: gradio, free CPU) gets: README.md
# (the card, this folder's README.md), app.py, core.py, requirements.txt, test_app.py, logs/ (the test output) and
# author_code/ (unchanged author files with their LICENSE). These are all the files the Space holds.
# Upload (after review):
#   HfApi().upload_folder(folder_path=OUT, repo_id="Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755",
#                         repo_type="space")
# Fails if a relative link in the card points to a missing file, if the author files do not match their SHA-256, or if
# a private string (user name, host name, home path) is in a staged file.
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER="$(dirname "$APP")"
OUT="${1:-$PAPER/local/workflow_space}"
rm -rf "$OUT"; mkdir -p "$OUT"

cp "$APP/README.md" "$APP/app.py" "$APP/core.py" "$APP/requirements.txt" "$APP/test_app.py" "$OUT/"
cp -r "$APP/logs" "$APP/author_code" "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

python3 - "$OUT" <<'PY'
import hashlib, re, sys
from pathlib import Path
out = Path(sys.argv[1])
# Author files: the SHA-256 list in core.py.
listed = dict(re.findall(r'"([\w.]+)": "([0-9a-f]{64})"', (out / "core.py").read_text().split("AUTHOR_SHA256 = {")[1].split("}")[0]))
for name, digest in listed.items():
    got = hashlib.sha256((out / "author_code" / name).read_bytes()).hexdigest()
    if got != digest:
        sys.exit(f"author_code/{name}: SHA-256 {got} != {digest}")
# Card links: relative ones must exist in the Space folder.
for target in re.findall(r"\]\(([^)\s]+)\)", (out / "README.md").read_text()):
    if re.match(r"[a-z]+:|#|/", target):
        continue
    if not (out / target.split("#")[0]).exists():
        sys.exit(f"README links to a file the Space does not hold: {target}")
print(f"author files: {len(listed)} match core.AUTHOR_SHA256")
PY

pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
if grep -rlaE "$pat" "$OUT"; then echo "private string found in the files above" >&2; exit 1; fi
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
