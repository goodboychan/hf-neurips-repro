"""Copy a Harbor job directory into validation/jobs/<name>/ with local details scrubbed.

Text files get absolute paths, the local user name and the host name replaced by placeholders
(<repo>, <jobs-dir>, <home>, <user>, <host>); then the copy is searched again and the script fails if
any of them is left. Binary files are copied unchanged.
    python3 harbor/tools/save_job.py JOB_DIR [NAME]
"""

import getpass
import os
import re
import shutil
import socket
import sys
from pathlib import Path

HARBOR = Path(__file__).resolve().parents[1]
REPO = HARBOR.parents[2]
DEST_ROOT = HARBOR / "validation" / "jobs"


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
        out.write_text(text)
    leaks = []
    for f in dest.rglob("*"):
        if f.is_file():
            blob = f.read_bytes()
            for w in (home, user, host):
                if w and w.encode() in blob:
                    leaks.append(f"{f.relative_to(dest)} contains a local name")
    if leaks:
        sys.exit("\n".join(sorted(set(leaks))))
    print(f"saved {dest.relative_to(REPO)}")


if __name__ == "__main__":
    main()
