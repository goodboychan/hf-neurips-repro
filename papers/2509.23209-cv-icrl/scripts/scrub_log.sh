#!/usr/bin/env bash
# Copy a log into logs/ with machine- and account-specific details removed
# (repo path, home dir, user, host).
# Usage: scripts/scrub_log.sh <input> <output>
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
sed -e "s#${REPO}#<repo>#g" -e "s#${HOME}#~#g" -e "s#$(id -un)#<user>#g" -e "s#$(hostname)#<host>#g" \
  "$1" > "$2.tmp"
mv "$2.tmp" "$2"
if grep -a -q -e "$(id -un)" -e "$(hostname)" "$2"; then
  echo "scrub_log: machine/account details still present in $2" >&2; exit 1
fi
