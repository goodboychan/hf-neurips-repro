#!/bin/bash
# Task 1.2 trial batch: the user's rule of 2026-12-04, added during the batch: "If the batch total is above
# $17 before the last trial starts, stop and ask me before starting it."
#
# The running tools/run_trials.py fixed its trial list at start and starts each trial right after the
# previous one, so this watcher pauses the runner's own process (SIGSTOP) while the second-last trial runs;
# that trial (a separate harbor process) is not affected. When the trial's harbor process has exited, it
# sums Harbor's cost_usd over every v12-trial job of the batch. At or below the limit it resumes the runner
# (SIGCONT), which then logs and saves the trial and starts the last one as planned. Above the limit it
# leaves the runner paused and logs HOLD; the user decides (resume: kill -CONT PID; stop: stop the unit,
# then save the second-last trial with tools/save_job.py).
#     tools/v12_hold_last.sh RUNNER_PID JOBS_DIR [LIMIT_USD]
set -u
PID=$1
JOBS=$2
LIMIT=${3:-17}
HARBOR=$(cd "$(dirname "$0")/.." && pwd)
LOG=$HARBOR/validation/trials_run_v1.2.log
SECOND_LAST=v12-trial-gpt-6.2-astra-3
LAST=v12-trial-claude-fable-5-2-3
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a "$LOG"; }

until grep -q "start $SECOND_LAST " "$LOG"; do
  if grep -qE "STOP|batch done" "$LOG"; then echo "runner ended before $SECOND_LAST; nothing to do"; exit 0; fi
  kill -0 "$PID" 2>/dev/null || { echo "runner $PID is gone"; exit 1; }
  sleep 5
done
sleep 5
CHILD=$(pgrep -P "$PID" -f "job-name $SECOND_LAST" | head -1)
kill -STOP "$PID"
say "PAUSE runner during $SECOND_LAST (user's rule: ask before $LAST if the batch total is above \$$LIMIT)"
[ -n "$CHILD" ] || { say "HOLD: could not find the harbor process of $SECOND_LAST; runner left paused"; exit 1; }
while [ -e "/proc/$CHILD" ] && [ "$(awk '{print $3}' "/proc/$CHILD/stat" 2>/dev/null)" != "Z" ]; do sleep 10; done
TOTAL=$(python3 -I - "$JOBS" <<'EOF'
import json, sys
from pathlib import Path
total = 0.0
for res in Path(sys.argv[1]).glob("v12-trial-*/*/result.json"):
    total += ((json.loads(res.read_text()).get("agent_result") or {}).get("cost_usd") or 0.0)
print(f"{total:.2f}")
EOF
)
if python3 -c "import sys; sys.exit(0 if float('$TOTAL') <= float('$LIMIT') else 1)"; then
  say "RESUME runner: batch total \$$TOTAL after $SECOND_LAST is at most \$$LIMIT; $LAST starts as planned"
  kill -CONT "$PID"
else
  say "HOLD before $LAST: batch total \$$TOTAL after $SECOND_LAST is above \$$LIMIT; runner paused, asking the user"
fi
