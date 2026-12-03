#!/bin/bash
# Verifier entrypoint. Runs in the separate verifier container (no network); only /app/results.json
# is copied in from the agent's container.
set -u
mkdir -p /logs/verifier
python3 -I /tests/check.py --results /app/results.json --reference /tests/reference.json --out /logs/verifier
# Never leave the reward unset, whatever happened above.
if [ ! -s /logs/verifier/reward.json ]; then
  echo '{"reward": 0.0, "valid_file": 0.0, "sarsa_cos": 0.0, "sarsa_scale": 0.0, "ac_cos": 0.0, "ac_scale": 0.0}' \
    > /logs/verifier/reward.json
fi
exit 0
