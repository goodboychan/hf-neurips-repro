"""Copy log files into the repository with local details scrubbed, then run the secrets check on the copies.

    python3 rl_env/tools/scrub_copy.py DEST_DIR FILE [FILE ...] [--gzip]

The same substitutions as save_job.py: absolute paths of the repository, the jobs directory and the home directory
become <repo>, <home>; the local user and host names <user>, <host>; IPv4 addresses other than 127.0.0.1 and
0.0.0.0 <ip>. With --gzip, .jsonl files are written as .jsonl.gz (deterministic: no name or time in the header).
If the secrets check finds anything in a copy, every copy of this call is deleted and the script fails. The result
(counts only) is appended to rl_env/validation/secrets_check.log.
"""

import getpass
import gzip
import re
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import secrets_check  # noqa: E402
from save_job import scrub_ips  # noqa: E402

RL_ENV = Path(__file__).resolve().parents[1]
REPO = RL_ENV.parents[2]
CHECK_LOG = RL_ENV / "validation" / "secrets_check.log"


def scrub(text):
    home, user, host = str(Path.home()), getpass.getuser(), socket.gethostname()
    for old, new in ((str(REPO), "<repo>"), (home, "<home>")):
        text = text.replace(old, new)
    for word, new in ((user, "<user>"), (host, "<host>")):
        if word:
            text = re.sub(rf"\b{re.escape(word)}\b", new, text)
    return scrub_ips(text)


def main():
    args = [a for a in sys.argv[1:] if a != "--gzip"]
    use_gzip = "--gzip" in sys.argv[1:]
    dest = Path(args[0]).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    written, n_ips = [], 0
    for src in map(Path, args[1:]):
        text, n = scrub(src.read_text())
        n_ips += n
        if use_gzip and src.suffix == ".jsonl":
            out = dest / (src.name + ".gz")
            with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
                f.write(text.encode())
            plain = text.encode()
        else:
            out = dest / src.name
            out.write_text(text)
            plain = None
        written.append((out, plain))
    # scan the copies (the decompressed text for .gz files, so nothing hides in the compression)
    tmp = []
    for out, plain in written:
        if plain is not None:
            t = out.with_name(out.name + ".scan")
            t.write_bytes(plain)
            tmp.append(t)
    found, n_files, keys_info = secrets_check.scan([o for o, p in written if p is None] + tmp)
    for t in tmp:
        t.unlink()
    for kind in found:
        found[kind] = {Path(f).name: c for f, c in found[kind].items()}
    ok, lines = secrets_check.report(found, n_files, keys_info, label=f"{dest.name}: ")
    lines[0] += f"; ipv4 scrubbed {n_ips}"
    if not ok:
        for out, _ in written:
            out.unlink()
        sys.exit("\n".join(lines) + "\nsecrets check failed: the copies were deleted")
    with CHECK_LOG.open("a") as log:
        log.write(f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ')} {lines[0]}\n")
    print(lines[0])
    for out, _ in written:
        print(f"wrote {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
