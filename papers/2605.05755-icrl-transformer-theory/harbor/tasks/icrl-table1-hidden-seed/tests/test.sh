#!/bin/bash
# Verifier entry point (task 1.2). Runs as root in the separate verifier container (no network).
# Only /app/reproduce.py is copied in from the agent's container. verify.py runs it as the
# unprivileged user `runner` for the hidden seeds and grades the outputs.
set -u
export PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin
umask 022
mkdir -p /logs/verifier

# Lock down before any agent code runs. /tests holds the hidden seeds and the reference values;
# /logs holds the reward files (Harbor makes /logs/verifier mode 777, so close its parent instead).
chown -R root:root /tests
chmod -R go-rwx /tests
chmod 700 /logs
# Harbor creates the artifact's parent directory (/app) with mode 777 when it copies reproduce.py in.
chown root:root /app
chmod 755 /app
# Harbor stages uploads in /tmp on some backends (Modal: /tmp/runtime_upload_<id>.tar.gz, removed
# after extraction). Nothing in /tmp is needed here, so empty it before the agent's program runs.
find /tmp -mindepth 1 -maxdepth 1 -exec rm -rf {} +

python3 -I /tests/verify.py --tests /tests --out /logs/verifier

# Whatever happened above: no process of `runner` may outlive the grading, and the reward is
# never left unset.
setpriv --reuid=runner --regid=runner --clear-groups --no-new-privs -- \
  python3 -I -c 'import os, signal; os.kill(-1, signal.SIGKILL)' 2>/dev/null || true
if [ ! -s /logs/verifier/reward.json ] || [ -L /logs/verifier/reward.json ]; then
  rm -f /logs/verifier/reward.json
  echo '{"reward": 0.0, "valid_file": 0.0, "run_1": 0.0, "run_2": 0.0, "sarsa_cos": 0.0, "sarsa_scale": 0.0, "ac_cos": 0.0, "ac_scale": 0.0}' \
    > /logs/verifier/reward.json
fi
chmod 755 /logs
exit 0
