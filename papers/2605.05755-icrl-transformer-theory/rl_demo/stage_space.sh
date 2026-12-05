#!/usr/bin/env bash
# Assemble the Hugging Face Space folder of the construction-environment demo (no upload).
# Usage: bash rl_demo/stage_space.sh [OUT_DIR]          (default: local/rldemo_space)
# The Space (proposed: Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo, sdk: gradio, CPU Basic) gets:
#   README.md (the card: this folder's README.md), app.py, demo_core.py, run_program.py, walkthrough.py, live.py,
#   walkthrough/, records/ (the data file and the walkthrough's facts), requirements.in/.txt, test_app.py, logs/,
#   and for reading (they need the repository to run): build_data.py, check_pages.py, check_space.py, stage_space.sh,
#   spacelike/,
#   assets/ (the card's screenshots), LICENSE (the repository's MIT licence, with the author-code notice, and the
#   base model's licence) and, copied from rl_env/: verifier_core.py (core/), render.py (variants/) and
#   paper_prompts/*.npy (variants/paper_prompts/).
# Fails if a copied file's SHA-256 is not the one in demo_core.COPIED (the rl_env file of every committed result), if
# the data file's verifier hash differs, if a relative link in the card points to a missing file, if a private string
# (user name, host name, home path) or a token is in a staged file (rl_env/tools/secrets_check.py), or if the staged
# folder's own test fails (test_app.py --quick, run in the staged folder).
# Upload (after the user's approval; diff against the live Space first):
#   HfApi().upload_folder(folder_path=OUT, repo_id=<space>, repo_type="space")
set -euo pipefail
DEMO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PAPER="$(dirname "$DEMO")"
RL_ENV="$PAPER/rl_env"
OUT="${1:-$PAPER/local/rldemo_space}"
PY="${PY:-$PAPER/local/rldemo-venv/bin/python}"
rm -rf "$OUT"; mkdir -p "$OUT/paper_prompts"

cp "$DEMO/README.md" "$DEMO/app.py" "$DEMO/demo_core.py" "$DEMO/run_program.py" "$DEMO/walkthrough.py" "$DEMO/live.py" \
   "$DEMO/requirements.in" "$DEMO/requirements.txt" "$DEMO/test_app.py" "$DEMO/build_data.py" "$DEMO/check_pages.py" "$DEMO/check_space.py" \
   "$DEMO/stage_space.sh" "$OUT/"
cp -r "$DEMO/walkthrough" "$DEMO/records" "$DEMO/logs" "$DEMO/spacelike" "$OUT/"
if [ -d "$DEMO/assets" ]; then cp -r "$DEMO/assets" "$OUT/"; fi
cp "$RL_ENV/core/verifier_core.py" "$OUT/verifier_core.py"
cp "$RL_ENV/variants/render.py" "$OUT/render.py"
cp "$RL_ENV/variants/paper_prompts/paper-sarsa.npy" "$RL_ENV/variants/paper_prompts/paper-ac.npy" "$OUT/paper_prompts/"
{ cat "$PAPER/../../LICENSE"; cat <<'EOF'

-------------------------------------------------------------------------------
The recorded completions in records/ were written by Qwen/Qwen3-4B-Instruct-2507 (revision
cdbee75f17c01a7cc42f958dc650907174af0554), with and without a LoRA adapter trained on this environment; the model
is distributed under the Apache License, Version 2.0 (https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).
verifier_core.py states the layer of the authors' code of arXiv 2605.05755 (MIT License, Copyright (c) 2026
Haodong Liang; see above).
EOF
} > "$OUT/LICENSE"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

"$PY" -I -B - "$OUT" "$RL_ENV" <<'PY'
import gzip, hashlib, json, os, re, sys
from pathlib import Path
out, rl_env = Path(sys.argv[1]), Path(sys.argv[2])
src = (out / "demo_core.py").read_text()
table = src.split("COPIED = {", 1)[1].split("\n}\n", 1)[0]
copied = re.findall(r'"([\w./-]+)": \("([\w./-]+)",\s*"([0-9a-f]{64})"\)', table)
assert len(copied) == 4, copied
for name, rel, digest in copied:
    got = hashlib.sha256((out / name).read_bytes()).hexdigest()
    orig = hashlib.sha256((rl_env / rel).read_bytes()).hexdigest()
    if not (got == digest == orig):
        sys.exit(f"{name}: SHA-256 {got} (staged) / {orig} (rl_env/{rel}) / {digest} (demo_core.COPIED)")
    print(f"copied {name} from rl_env/{rel}: SHA-256 {digest}")
with gzip.open(out / "records" / "recorded.json.gz", "rt") as f:
    rec = json.load(f)
if rec["verifier_core_sha256"] != dict((n, d) for n, _, d in copied)["verifier_core.py"]:
    sys.exit("the data file was scored with another verifier_core.py")
print(f"data file: {rec['kind']}, {len(rec['variants'])} variants, models {sorted(rec['samples'])}")
for target in re.findall(r"\]\(([^)\s]+)\)", (out / "README.md").read_text()):
    if re.match(r"[a-z]+:|#|/", target):
        continue
    if not (out / target.split("#")[0]).exists():
        if target.startswith("logs/") and os.environ.get("RLDEMO_STAGE_FOR_TEST") == "1":
            print(f"(for the container test: {target} is written by that test)")
            continue
        sys.exit(f"README links to a file the Space does not hold: {target}")
PY

"$PY" -I "$RL_ENV/tools/secrets_check.py" "$OUT"
(cd "$OUT" && "$PY" -I -B test_app.py --quick > /dev/null) || { echo "the staged folder's test fails" >&2; exit 1; }
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
