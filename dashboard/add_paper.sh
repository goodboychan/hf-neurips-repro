#!/usr/bin/env bash
# Add (or replace) one paper's project on the dashboard Space: build it from committed files, check every
# value against its source, upload. Run from anywhere; needs the env of dashboard/env/requirements.txt and
# a Hub login with write access to the Space. Uploads: ask the user first.
#
#   bash dashboard/add_paper.sh 2603.20103
#   bash dashboard/add_paper.sh 2603.20103 --validation-hub <dataset repo id>@<40-char commit>
#
# --validation-hub (2603.20103 only): the Hub dataset, at a pinned commit, that holds the runs'
# evaluations.npz (validation history; *.npz is not in git). Without it only the test returns are logged.
set -euo pipefail
cd "$(dirname "$0")/.."
paper=${1:?usage: add_paper.sh <arXiv id> [--validation-hub REPO@COMMIT]}
shift
build_extra=()
check_extra=()
if [[ ${1:-} == --validation-hub ]]; then
  ref=${2:?--validation-hub needs REPO@COMMIT}
  repo=${ref%@*}
  rev=${ref#*@}
  dir=dashboard/local/validation/$paper
  hf download "$repo" --repo-type dataset --revision "$rev" --include "*evaluations.npz" --local-dir "$dir"
  build_extra=(--validation-root "$dir" --validation-ref "$ref")
  check_extra=(--validation-root "$dir")
fi
log=dashboard/logs
python dashboard/build.py "$paper" "${build_extra[@]}" 2>&1 | tee "$log/build_$paper.log"
python dashboard/check_dashboard.py "$paper" "${check_extra[@]}" 2>&1 | tee "$log/check_dashboard_$paper.log"
python dashboard/deploy.py "$paper" 2>&1 | tee "$log/deploy_$paper.log"
