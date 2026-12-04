#!/usr/bin/env bash
# Fail if a staged folder holds a private string before it is uploaded: this machine's user name, host name or
# home-folder path or an access token (Hugging Face, OpenAI/Anthropic-style, AWS, GitHub), in any file, or an email
# address in a text file (in binary checkpoints random bytes look like addresses).
# The author configs contain `features_extractor@algorithm.goal` (a Hydra interpolation, not an address): allowed.
# Usage: bash scripts/scan_private.sh DIR
set -euo pipefail
dir="${1:?usage: scan_private.sh DIR}"
private="$(id -un)|$(hostname)|$(dirname "$HOME")/"
tokens='hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}'
email='[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
bad=0
if grep -rlaE "$private|$tokens" "$dir"; then echo "private string or token in the files above" >&2; bad=1; fi
hits="$(grep -rhoIE "$email" "$dir" | grep -vx 'features_extractor@algorithm\.goal' | sort -u || true)"
if [ -n "$hits" ]; then echo "email-like strings: $hits" >&2; bad=1; fi
[ "$bad" = 0 ] && echo "scan: no private strings, tokens or email addresses in $(find "$dir" -type f | wc -l) files"
exit "$bad"
