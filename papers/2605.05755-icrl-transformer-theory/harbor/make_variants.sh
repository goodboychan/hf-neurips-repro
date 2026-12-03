#!/bin/bash
# Build copies of the task whose solution/ is one of the baselines, so that `harbor run -a oracle`
# grades each baseline with the real verifier:
#   ./make_variants.sh OUT_DIR
#   harbor run -p OUT_DIR/authors_seed2 -a oracle
# Variants:
#   authors_seed2  the authors' saved seed-2 run shipped in /app/code/runs (computed like the oracle)
#   paper_table1   the cosines printed in the paper's Table 1 (no scale factors)
#   seed0          the oracle pipeline with seed 0 instead of 3 (a real training run, ~5-15 min)
#   malformed      a results file that is not JSON
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?usage: make_variants.sh OUT_DIR}"
TASK="$HERE/tasks/icrl-table1-seed3"
NAME="neurips26/icrl-transformer-table1-seed3"
for v in authors_seed2 paper_table1 seed0 malformed; do
  d="$OUT/$v"
  rm -rf "$d"
  mkdir -p "$d"
  cp -R "$TASK/instruction.md" "$TASK/task.toml" "$TASK/environment" "$TASK/tests" "$d/"
  sed -i.bak "s#^name = \"$NAME\"#name = \"$NAME--$v\"#" "$d/task.toml"
  rm -f "$d/task.toml.bak"
  mkdir -p "$d/solution"
  if [ "$v" = seed0 ]; then
    cp "$TASK/solution/"* "$d/solution/"
    sed -i.bak 's/^SEED="${SEED:-3}"/SEED="${SEED:-0}"/' "$d/solution/solve.sh"
    rm -f "$d/solution/solve.sh.bak"
  else
    cp "$HERE/baselines/$v/"* "$d/solution/"
  fi
  chmod +x "$d/solution/solve.sh"
done
ls "$OUT"
