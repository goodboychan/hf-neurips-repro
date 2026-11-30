#!/usr/bin/env bash
# Copy a log into logs/ with machine- and account-specific details removed
# (repo path, home dir, user, host, Modal dashboard URLs and workspace name).
# Usage: scripts/scrub_log.sh <input> <output>
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
# The Modal workspace name is looked up at run time so it is never written into this file.
WS="$(modal profile current 2>/dev/null || true)"
args=(-e "s#${REPO}#<repo>#g" -e "s#${HOME}#~#g" -e "s#$(id -un)#<user>#g"
      -e "s#$(hostname)#<host>#g" -e "s#https://modal\.com/[^ │]*#<modal-url>#g")
[ -n "$WS" ] && args+=(-e "s#${WS}#<workspace>#g")
sed "${args[@]}" "$1" > "$2"
pat=(-e "$(id -un)" -e "$(hostname)")
[ -n "$WS" ] && pat+=(-e "$WS")
if grep -a -q "${pat[@]}" "$2"; then
  echo "scrub_log: machine/account details still present in $2" >&2; exit 1
fi
