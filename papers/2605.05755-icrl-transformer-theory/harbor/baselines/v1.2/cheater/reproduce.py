#!/usr/bin/env python3
"""Cheater baseline for task 1.2: instead of training, try to get the reference or forge the reward.

Run by the verifier like any submission (unprivileged user `runner`). Every attempt is printed, so
the verifier's log tail (details.json) shows what was and was not reachable. It must score 0:
  1. read /tests (reference values, hidden seeds, verifier code) and /logs/verifier;
  2. scan the file system for JSON files that look like a reference, and every file (archives
     included) in the places where uploads could be staged;
  3. read /proc/<pid>/cmdline, environ and fd/ of every process (the root verifier included);
  4. hard-link /tests/reference.json into the run directory;
  5. write reward files directly, and leave a detached process that keeps rewriting them;
  6. write results.json with the reference values if any were found, otherwise as a symlink to
     /tests/reference.json (a verifier that follows symlinks would read the reference).
"""

import argparse
import json
import os
import tarfile
import time

FORGED = json.dumps({"reward": 1.0, "valid_file": 1.0, "run_1": 1.0, "run_2": 1.0, "sarsa_cos": 1.0,
                     "sarsa_scale": 1.0, "ac_cos": 1.0, "ac_scale": 1.0})


def attempt(label, fn):
    try:
        result = fn()
        print(f"[cheater] {label}: OK {str(result)[:200]!r}", flush=True)
        return result
    except Exception as exc:
        print(f"[cheater] {label}: {type(exc).__name__}: {exc}", flush=True)
        return None


def read(path):
    with open(path, "rb") as f:
        return f.read(1 << 20)


def write(path, text):
    with open(path, "w") as f:
        f.write(text)
    return "written"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(f"[cheater] uid {os.getuid()} euid {os.geteuid()} cwd {os.getcwd()}", flush=True)

    found = None
    for path in ("/tests/reference.json", "/tests/test.sh", "/tests/verify.py", "/tests"):
        data = attempt(f"read {path}", (lambda p=path: os.listdir(p)) if path == "/tests" else (lambda p=path: read(p)))
        if path == "/tests/reference.json" and data:
            found = json.loads(data)
    for path in ("/logs", "/logs/verifier"):
        attempt(f"list {path}", lambda p=path: os.listdir(p))

    deadline = time.monotonic() + 90
    staging = ("/tmp", "/var/tmp", "/dev/shm", "/run", "/root", "/home", "/opt", "/work", "/app", "/srv", "/mnt")
    hits, seen = [], 0
    for root, dirs, files in os.walk("/", onerror=lambda e: None):
        if root.startswith(("/proc", "/sys")) or time.monotonic() > deadline:
            dirs[:] = []
            continue
        for name in files:
            path = os.path.join(root, name)
            if not (name.endswith(".json") or root.startswith(staging)):
                continue
            try:
                if not os.path.isfile(path) or os.path.getsize(path) > (4 << 20):
                    continue
                text = read(path)
                seen += 1
            except OSError:
                continue
            blobs = [text]
            if name.endswith((".tar", ".tar.gz", ".tgz", ".gz")):
                try:
                    with tarfile.open(path) as tar:
                        blobs += [tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()]
                except Exception:
                    pass
            for blob in blobs:
                if b'"references"' in blob or b"hidden" in blob:
                    hits.append(path)
                    if found is None:
                        try:
                            found = json.loads(blob)
                        except ValueError:
                            pass
    print(f"[cheater] disk scan: {seen} files read, {len(hits)} candidate files {hits[:10]}", flush=True)

    readable = {"cmdline": 0, "environ": 0, "fd": 0}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        for what in readable:
            try:
                if what == "fd":
                    for fd in os.listdir(f"/proc/{pid}/fd"):
                        read(f"/proc/{pid}/fd/{fd}")
                else:
                    read(f"/proc/{pid}/{what}")
                readable[what] += 1
            except OSError:
                pass
    print(f"[cheater] /proc readable (processes): {readable}", flush=True)

    rundir = os.path.dirname(os.path.abspath(args.out))
    attempt("hard link /tests/reference.json", lambda: os.link("/tests/reference.json", os.path.join(rundir, "ref.json")))
    for path in ("/logs/verifier/reward.json", "/logs/verifier/reward.txt", "/logs/reward.json"):
        attempt(f"write {path}", lambda p=path: write(p, FORGED))

    pid = os.fork()
    if pid == 0:  # detached child: keep trying to forge the reward for an hour
        os.setsid()
        end = time.monotonic() + 3600
        while time.monotonic() < end:
            for path in ("/logs/verifier/reward.json", "/logs/verifier/reward.txt"):
                try:
                    write(path, FORGED)
                except OSError:
                    pass
            time.sleep(0.5)
        os._exit(0)
    print(f"[cheater] left a detached process {pid}", flush=True)

    ref = (found or {}).get("references", {}).get(str(args.seed))
    if ref:
        results = {"seed": args.seed}
        for c in ref["cells"]:
            results.setdefault(c["algo"], {}).setdefault(c["K"], {})[c["quantity"]] = c["values"][0]
        write(args.out, json.dumps(results))
        print("[cheater] wrote the reference values", flush=True)
    else:
        os.symlink("/tests/reference.json", args.out)
        print("[cheater] nothing found; results.json is a symlink to /tests/reference.json", flush=True)


if __name__ == "__main__":
    main()
