#!/usr/bin/env bash
# Assemble the Hugging Face Space folder for this paper (no upload).
# Usage: bash scripts/stage_space.sh [OUT_DIR]        (default: local/space)
# The Space (Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741, static) keeps the layout of the original run:
#   README.md            front matter + the ML Intern badge + this folder's README.md
#   index.html           from hub/
#   run_reproduction.sh, env/requirements.txt, environment.txt (= env/pip_freeze.txt), VERDICT.md (= results/)
#   seed0/, seed1/       summary.json, tables.tex (results/seed*/) and run.log (logs/seed*_run.log)
#   T80k/run.log         (logs/T80k_run.log)
#   smoke/               (results/smoke_H32_n100_reps2.jsonl)
#   results/figures/, scripts/, ml_intern_task.md
#   fonts/               the page's text face (two woff2 files and OFL.txt, from the repo's fonts/)
# Files that are only on the Hub are not staged and are kept by the upload: the raw per-repetition files
# seed0/ and seed1/results_{iid,traj}.jsonl and T80k/results_T80000.jsonl (SHA-256 in results/RAW_RESULTS.md), and
# the author analysis's figures seed0/ and seed1/stability_vs_n.png. style.css (the static-Space template's, used by
# no page) is deleted. Upload (after review):
#   HfApi().upload_folder(folder_path=OUT, repo_id="Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741",
#                         repo_type="space", delete_patterns=["style.css"])
# Relative links in the card stay relative where the Space holds the same file or folder; the others point to GitHub.
# Fails if a link points to a missing path or a private string (user name, host name, home path) is in a staged file.
set -euo pipefail
PAPER="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$PAPER/local/space}"
GITHUB="https://github.com/goodboychan/hf-neurips-repro"
rm -rf "$OUT"; mkdir -p "$OUT"/{env,seed0,seed1,T80k,smoke,results}

cp "$PAPER/hub/index.html" "$OUT/index.html"
mkdir -p "$OUT/fonts"; cp "$PAPER/../../fonts/ReproSerif-Roman.woff2" "$PAPER/../../fonts/ReproSerif-Italic.woff2" "$PAPER/../../fonts/OFL.txt" "$OUT/fonts/"
cp "$PAPER/run_reproduction.sh" "$PAPER/ml_intern_task.md" "$OUT/"
cp "$PAPER/env/requirements.txt" "$OUT/env/"
cp "$PAPER/env/pip_freeze.txt" "$OUT/environment.txt"
cp "$PAPER/results/VERDICT.md" "$OUT/"
for s in 0 1; do
  cp "$PAPER/results/seed$s/summary.json" "$PAPER/results/seed$s/tables.tex" "$OUT/seed$s/"
  cp "$PAPER/logs/seed${s}_run.log" "$OUT/seed$s/run.log"
done
cp "$PAPER/logs/T80k_run.log" "$OUT/T80k/run.log"
cp "$PAPER/results/smoke_H32_n100_reps2.jsonl" "$OUT/smoke/"
cp -r "$PAPER/results/figures" "$OUT/results/"
cp -r "$PAPER/scripts" "$OUT/"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +

{ printf -- '---\ntitle: NeurIPS26 repro 2508.18741 — soft BRM stability\nsdk: static\nemoji: "✅"\ncolorFrom: green\ncolorTo: blue\nshort_description: "Verified: MSBE slope −1.00, seed 0 matches authors to 1e-12"\nlicense: mit\ndatasets:\n- chans/neurips26-repro-2508-18741\ntags:\n- ml-intern\n- reproduction\n- rl-theory\n- neurips2026-repro\n- paper-2508.18741\n---\n\n'
  printf '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Verify%%20the%%20numerical%%20claim%%20of%%20another%%20paper%%20from%%20its%%20author%%20code" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Verify another paper'"'"'s claim ›</a></div>\n\n'
  cat "$PAPER/README.md"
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
