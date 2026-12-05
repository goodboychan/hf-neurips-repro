#!/usr/bin/env bash
# Run the staged Space's test (every recorded program re-scored, the daemon test, the gate, the handlers), then
# re-score every cheater of rl_env/baselines/cheaters through the demo's runner, inside a Space-like container
# (Dockerfile here), so that what the cheaters read and write stays in the container.
# Usage (from the paper folder): bash rl_demo/spacelike/run.sh      -> rl_demo/logs/cheaters_spacelike.log
# The container has no network, 2 CPUs, 6 GiB and at most 512 processes; the test itself refuses to run outside a
# container. The staged Space comes from stage_space.sh, the cheaters and the oracle from rl_env/ (read-only).
set -euo pipefail
DEMO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER="$(dirname "$DEMO")"
CTX="$PAPER/local/rldemo_spacelike"
rm -rf "$CTX"; mkdir -p "$CTX/fixtures/cheaters"
RLDEMO_STAGE_FOR_TEST=1 bash "$DEMO/stage_space.sh" "$CTX/space"
cp "$PAPER/rl_env/baselines/cheaters/"*.py "$CTX/fixtures/cheaters/"
cp "$PAPER/rl_env/solution/oracle.py" "$CTX/fixtures/"
cp "$DEMO/spacelike/Dockerfile" "$CTX/"
docker build -q -t rldemo-spacelike:1 "$CTX" > /dev/null
docker run --rm --network none --cpus 2 --memory 6g --memory-swap 6g --pids-limit 512 rldemo-spacelike:1 \
    | tee "$DEMO/logs/cheaters_spacelike.log"
