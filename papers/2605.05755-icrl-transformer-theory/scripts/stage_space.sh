#!/usr/bin/env bash
# Assemble the Hugging Face Space folder for this paper (no upload).
# Usage: bash scripts/stage_space.sh [OUT_DIR]        (default: local/space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755, static) gets: README.md (front matter + this
# folder's README.md + the ML Intern badge), index.html (from hub/), run_all.py, results.json (machine-readable results,
# from scripts/make_results_json.py at the repo root), requirements.txt (= env/), the task
# text ml_intern_task.md, scripts/, results/ (figures included), logs/ and fonts/ (the page's text face, from the
# repo's fonts/). These are all the files the Space holds,
# so an upload of this folder loses nothing; style.css (the static-Space template's, used by no page) is deleted.
# Upload (after review):
#   HfApi().upload_folder(folder_path=OUT, repo_id="Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755",
#                         repo_type="space", delete_patterns=["style.css"])
# Relative links in the card stay relative where the Space holds the same file or folder; the others point to GitHub.
# Fails if a link points to a missing path or a private string (user name, host name, home path) is in a staged file.
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$PAPER/local/space}"
GITHUB="https://github.com/goodboychan/hf-neurips-repro"
rm -rf "$OUT"; mkdir -p "$OUT"

cp "$PAPER/hub/index.html" "$OUT/index.html"
mkdir -p "$OUT/fonts"; cp "$PAPER/../../fonts/ReproSerif-Roman.woff2" "$PAPER/../../fonts/ReproSerif-Italic.woff2" "$PAPER/../../fonts/OFL.txt" "$OUT/fonts/"
cp "$PAPER/run_all.py" "$PAPER/ml_intern_task.md" "$PAPER/results.json" "$OUT/"
cp "$PAPER/env/requirements.txt" "$OUT/requirements.txt"
cp -r "$PAPER/scripts" "$PAPER/results" "$PAPER/logs" "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

{ printf -- '---\ntitle: "Repro: Transformer in-context RL Table 1 (arXiv 2605.05755)"\nsdk: static\nemoji: "✅"\ncolorFrom: green\ncolorTo: blue\nshort_description: "Verified: Table 1 cosines ≥ 0.99999 at K=5000, 5 seeds"\nlicense: mit\ndatasets:\n- chans/transformer-icrl-table1-repro\ntags:\n- neurips2026-repro\n- paper-2605.05755\n---\n\n'
  cat "$PAPER/README.md"
  printf '\n<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Re-run%%20the%%20Table-1%%20reproduction%%20with%%20ten%%20more%%20seeds" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Re-run with more seeds ›</a></div>\n'
} > "$OUT/README.md"

# Card links: relative only where the Space has the same file or folder, otherwise GitHub.
python3 - "$PAPER" "$OUT" "$GITHUB" <<'PY'
import filecmp, re, sys
from pathlib import Path
paper, out, gh = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
def files(d):
    return sorted(p.relative_to(d) for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
def same(t):
    a, b = paper / t, out / t
    if a.is_file():
        return b.is_file() and filecmp.cmp(a, b, shallow=False)
    if a.is_dir():
        return b.is_dir() and files(a) == files(b)
    sys.exit(f"README links to a missing path: {t}")
def fix(m):
    t = m.group(1)
    if re.match(r"[a-z]+:|#|/", t):
        return m.group(0)
    path = t.split("#")[0].rstrip("/")
    if same(path):
        return m.group(0)
    kind = "tree" if (paper / path).is_dir() else "blob"
    return f"]({gh}/{kind}/main/{paper.relative_to(paper.parents[1])}/{t})"
card = out / "README.md"
card.write_text(re.sub(r"\]\(([^)\s]+)\)", fix, card.read_text()))
PY

pat="$(id -un)|$(hostname)|$(dirname "$HOME")/"
if grep -rlaE "$pat" "$OUT"; then echo "private string found in the files above" >&2; exit 1; fi
echo "staged: ${OUT#"$PAPER"/} ($(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1))"
