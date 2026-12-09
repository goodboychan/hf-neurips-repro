# Copied from papers/2605.05755-icrl-transformer-theory/harbor/tools/secrets_check.py at commit 4b55646 (read-only there;
# another session runs its trials) and adapted for rl_env: also checks Hugging Face tokens.
"""Fail if files about to be committed or uploaded hold a secret or a local name.

    python3 rl_env/tools/secrets_check.py DIR [DIR ...]

Searches every file (text and binary, as bytes) for:
  key_value   the literal value of ANTHROPIC_API_KEY, OPENAI_API_KEY or SUBQ_API_KEY, read from the key file
              (AGENT_KEYS_FILE, default ~/.config/hf-neurips-repro/agent-keys.env) and compared in memory
  sk_token    any token that looks like an API key: sk-... or sk-ant-...
  hf_token    any token that looks like a Hugging Face token (hf_ and 30 or more letters and digits), and the
              value of the local Hugging Face token file if there is one (compared in memory)
  home_path   this machine's home-directory path
  host_name   this machine's host name (whole word)
  user_name   the local user name (whole word)
Only file names and counts are printed, never a matched value. Exit status 1 if anything is found.
save_job.py calls scan() on every job it saves.
"""

import getpass
import os
import re
import socket
import sys
from pathlib import Path

KEY_NAMES = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "SUBQ_API_KEY")
DEFAULT_KEYS_FILE = Path.home() / ".config" / "hf-neurips-repro" / "agent-keys.env"
SK_TOKEN = re.compile(rb"(?<![A-Za-z0-9])sk-(?:ant-)?[A-Za-z0-9_\-]{16,}")
HF_TOKEN = re.compile(rb"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{30,}")
HF_TOKEN_FILE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "token"
KINDS = ("key_value", "sk_token", "hf_token", "home_path", "host_name", "user_name")


def _key_values():
    path = Path(os.environ.get("AGENT_KEYS_FILE", DEFAULT_KEYS_FILE))
    values = []
    if not path.is_file():
        return values, False
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        name, sep, value = line.partition("=")
        if sep and name.strip() in KEY_NAMES:
            value = value.strip().strip("'\"")
            if len(value) >= 8:
                values.append(value.encode())
    return values, True


def _hf_token():
    try:
        value = HF_TOKEN_FILE.read_text().strip()
    except OSError:
        return None
    return value.encode() if len(value) >= 8 else None


def _word(text):
    return re.compile(rb"(?<![A-Za-z0-9_])" + re.escape(text.encode()) + rb"(?![A-Za-z0-9_])")


def scan(roots):
    """Return ({kind: {file: count}}, files_scanned, keys_loaded)."""
    keys, keys_file_found = _key_values()
    hf = _hf_token()
    home = str(Path.home()).encode()
    patterns = {"home_path": None, "host_name": _word(socket.gethostname()), "user_name": _word(getpass.getuser())}
    found = {k: {} for k in KINDS}
    n_files = 0
    for root in roots:
        root = Path(root)
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for f in files:
            n_files += 1
            blob = f.read_bytes()
            name = str(f)
            counts = {
                "key_value": sum(blob.count(k) for k in keys),
                "sk_token": len(SK_TOKEN.findall(blob)),
                "hf_token": len(HF_TOKEN.findall(blob)) + (blob.count(hf) if hf else 0),
                "home_path": blob.count(home) if len(home) > 1 else 0,
                "host_name": len(patterns["host_name"].findall(blob)),
                "user_name": len(patterns["user_name"].findall(blob)),
            }
            for kind, c in counts.items():
                if c:
                    found[kind][name] = c
    return found, n_files, (len(keys), keys_file_found)


def report(found, n_files, keys_info, label=""):
    n_keys, keys_file_found = keys_info
    total = {k: sum(v.values()) for k, v in found.items()}
    status = "PASS" if not any(total.values()) else "FAIL"
    keys_note = f"key values loaded {n_keys}" if keys_file_found else "key file not found"
    line = (f"{status} {label}files {n_files}, {keys_note}; "
            + ", ".join(f"{k} {total[k]}" for k in KINDS))
    lines = [line]
    for kind in KINDS:
        for name, c in sorted(found[kind].items()):
            lines.append(f"  {kind}: {name} ({c})")
    return status == "PASS", lines


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    found, n_files, keys_info = scan(sys.argv[1:])
    home = str(Path.home())
    ok, lines = report(found, n_files, keys_info)
    print("\n".join(l.replace(home, "~") for l in lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
