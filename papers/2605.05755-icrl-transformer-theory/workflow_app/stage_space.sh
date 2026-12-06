#!/usr/bin/env bash
# Assemble the Hugging Face Space folder of the workflow app (no upload).
# Usage: bash workflow_app/stage_space.sh [OUT_DIR]        (default: local/workflow_space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755, sdk: gradio, free CPU) gets: README.md
# (the card, this folder's README.md), app.py (the bound nodes and gr.Workflow), workflow.json (the graph),
# build_workflow.py (writes workflow.json), core.py, requirements.txt, test_app.py, check_construction.py (the check of
# the constructed transformer; test_app.py imports it), logs/ (the outputs of both), assets/
# (the card's GIF of a run on the canvas and its picture of the graph) and author_code/ (unchanged author files with their LICENSE). These are all the
# files the Space holds. Every file of the earlier gr.Blocks app has a new version here, so a plain upload replaces
# them all.
# Upload (after review):
#   HfApi().upload_folder(folder_path=OUT, repo_id="Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755",
#                         repo_type="space")
# Fails if a relative link in the card points to a missing file, if the author files do not match their SHA-256, if
# workflow.json is not what build_workflow.py writes, if the card still lacks the user's "Why I built this workflow"
# text (pass --allow-placeholder to stage for a local look anyway), or if a private string (user name, host name,
# home path) is in a staged file.
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER="$(dirname "$APP")"
ALLOW_PLACEHOLDER=0
if [ "${1:-}" = "--allow-placeholder" ]; then ALLOW_PLACEHOLDER=1; shift; fi
OUT="${1:-$PAPER/local/workflow_space}"
rm -rf "$OUT"; mkdir -p "$OUT"

cp "$APP/README.md" "$APP/app.py" "$APP/workflow.json" "$APP/build_workflow.py" "$APP/core.py" \
   "$APP/requirements.txt" "$APP/test_app.py" "$APP/check_construction.py" "$OUT/"
cp -r "$APP/logs" "$APP/author_code" "$OUT/"
if [ -d "$APP/assets" ]; then cp -r "$APP/assets" "$OUT/"; fi
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

python3 -B - "$OUT" "$ALLOW_PLACEHOLDER" <<'PY'
import hashlib, importlib.util, json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
# The graph: workflow.json must be what build_workflow.py writes.
spec = importlib.util.spec_from_file_location("build_workflow", out / "build_workflow.py")
builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
if json.loads((out / "workflow.json").read_text()) != builder.build():
    sys.exit("workflow.json is not what build_workflow.py writes: run python build_workflow.py")
# The card's "Why I built this workflow" section is the user's own text; it must be filled in before an upload.
card = (out / "README.md").read_text()
why = card.split("## Why I built this workflow", 1)
if len(why) != 2:
    sys.exit("the card has no '## Why I built this workflow' section")
body = why[1].split("\n## ", 1)[0]
body = re.sub(r"<!--.*?-->", "", body, flags=re.S).strip()
if not body and sys.argv[2] != "1":
    sys.exit("the card's 'Why I built this workflow' section is still the placeholder: ask the user for the text")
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
