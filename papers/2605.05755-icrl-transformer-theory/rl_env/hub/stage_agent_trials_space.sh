#!/usr/bin/env bash
# Assemble the static Hugging Face Space folder of the agent-trials page (no upload).
# Usage: bash rl_env/hub/stage_agent_trials_space.sh [OUT_DIR]     (default: local/agent_trials_space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials, static) gets: README.md (the card, from
# hub/agent_trials_space/README.md), index.html (results/agent_trials.html), agent_trials.png (results/) and
# agent_trials.json (validation/). Fails if a private string (user name, host name, home path) or a token is in a
# staged file (tools/secrets_check.py), or if a relative link in the card points to a missing file.
# Upload (after the user's approval; diff against the live Space first):
#   HfApi().upload_folder(folder_path=OUT, repo_id=<space>, repo_type="space")
set -euo pipefail
RL_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER="$(dirname "$RL_ENV")"
OUT="${1:-$PAPER/local/agent_trials_space}"
rm -rf "$OUT"; mkdir -p "$OUT"

cp "$RL_ENV/hub/agent_trials_space/README.md" "$OUT/README.md"
cp "$RL_ENV/results/agent_trials.html" "$OUT/index.html"
cp "$RL_ENV/results/agent_trials.png" "$OUT/agent_trials.png"
cp "$RL_ENV/validation/agent_trials.json" "$OUT/agent_trials.json"

python3 -I - "$OUT" <<'PY'
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
card = (out / "README.md").read_text()
links = [l.split("#")[0] for l in re.findall(r"\]\(([^)]+)\)", card) if "://" not in l and not l.startswith("#")]
missing = [l for l in links if l and not (out / l).exists()]
if missing:
    sys.exit(f"card links to missing files: {missing}")
print(f"card: {len(links)} relative links, all present")
PY
pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
if grep -rlaE "$pat" "$OUT"; then echo "private string found in the files above" >&2; exit 1; fi
python3 -I "$RL_ENV/tools/secrets_check.py" "$OUT" >/dev/null || { echo "secrets check failed" >&2; exit 1; }
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
