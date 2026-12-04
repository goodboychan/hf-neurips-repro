# Copied from papers/2605.05755-icrl-transformer-theory/harbor/tools/save_job.py at commit 4b55646 (read-only there;
# another session runs its trials) and adapted for rl_env: writes under rl_env/validation/.
"""Copy a Harbor job directory into rl_env/validation/jobs/<name>/ with local details scrubbed.

Text files get absolute paths, the local user name and the host name replaced by placeholders
(<repo>, <jobs-dir>, <home>, <user>, <host>), and IPv4 addresses other than 127.0.0.1 and 0.0.0.0 by
<ip>. Binary files are copied unchanged. Then tools/secrets_check.py searches the copy for the API key
values, sk-/sk-ant- tokens, the home path, the host name and the user name; if anything is found the
copy is deleted and the script fails. The result (counts only) is appended to
rl_env/validation/secrets_check.log.
    python3 rl_env/tools/save_job.py JOB_DIR [NAME]
"""

import getpass
import os
import re
import shutil
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True  # no __pycache__ (it would hold local paths)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import secrets_check  # noqa: E402

RL_ENV = Path(__file__).resolve().parents[1]
REPO = RL_ENV.parents[2]
DEST_ROOT = RL_ENV / "validation" / "jobs"
CHECK_LOG = RL_ENV / "validation" / "secrets_check.log"
OCTET = r"(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])"
IPV4 = re.compile(rf"(?<![0-9.]){OCTET}(?:\.{OCTET}){{3}}(?![0-9.])")
KEEP_IPS = {"127.0.0.1", "0.0.0.0"}


def scrub_ips(text):
    n = 0

    def sub(m):
        nonlocal n
        if m.group(0) in KEEP_IPS:
            return m.group(0)
        n += 1
        return "<ip>"

    return IPV4.sub(sub, text), n


def main():
    job = Path(sys.argv[1]).resolve()
    name = sys.argv[2] if len(sys.argv) > 2 else job.name
    dest = DEST_ROOT / name
    if dest.exists():
        shutil.rmtree(dest)
    home, user, host = str(Path.home()), getpass.getuser(), socket.gethostname()
    subs = [(str(job.parent), "<jobs-dir>"), (str(REPO), "<repo>"), (home, "<home>")]
    tmp = os.environ.get("TMPDIR")
    if tmp:
        subs.append((tmp, "<tmp>"))
    n_ips = 0
    words = [(re.compile(rf"\b{re.escape(w)}\b"), p) for w, p in ((user, "<user>"), (host, "<host>")) if w]
    for src in sorted(job.rglob("*")):
        out = dest / src.relative_to(job)
        if src.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            out.write_bytes(data)
            continue
        for old, new in subs:
            text = text.replace(old, new)
        for pattern, new in words:
            text = pattern.sub(new, text)
        text, n = scrub_ips(text)
        n_ips += n
        out.write_text(text)
    found, n_files, keys_info = secrets_check.scan([dest])
    for kind in found:
        found[kind] = {str(Path(f).relative_to(dest)): c for f, c in found[kind].items()}
    ok, lines = secrets_check.report(found, n_files, keys_info, label=f"{name}: ")
    lines[0] += f"; ipv4 scrubbed {n_ips}"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    if not ok:
        shutil.rmtree(dest)
        sys.exit("\n".join(lines) + "\nsecrets check failed: the copy was deleted")
    with CHECK_LOG.open("a") as log:
        log.write(f"{stamp} {lines[0]}\n")
    print(lines[0])
    print(f"saved {dest.relative_to(REPO)}")


if __name__ == "__main__":
    main()
