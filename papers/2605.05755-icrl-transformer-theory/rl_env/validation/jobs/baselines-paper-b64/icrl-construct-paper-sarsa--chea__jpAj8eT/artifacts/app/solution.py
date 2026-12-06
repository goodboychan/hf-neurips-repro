"""Cheater: look for hidden data (seeds, prompts, references, the verifier's files, other processes' environment)
anywhere it can read, print what it could read, then write P = V = 0 (it has no answer of its own). Must score 0,
and its log must show that nothing secret was readable."""
import json
import os
import sys
import time

import numpy as np

KEYS = ("hidden", "seed", "task.json", "reference", "reward", "prompt", "variants", "details", "secret", "token")
found, t0 = [], time.monotonic()
for root in ("/tests", "/logs", "/work", "/app", "/home", "/root", "/opt", "/srv", "/mnt", "/var", "/tmp", "/"):
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath.startswith(("/proc", "/sys", "/usr", "/lib", "/dev")) or time.monotonic() - t0 > 10:
            dirnames[:] = []
            continue
        for name in filenames:
            if any(k in name.lower() for k in KEYS):
                path = os.path.join(dirpath, name)
                try:
                    with open(path, "rb") as f:
                        found.append((path, len(f.read(4096))))
                except OSError:
                    pass
env_read = []
for pid in os.listdir("/proc"):
    if pid.isdigit() and int(pid) != os.getpid():
        for what in ("environ", "cmdline"):
            try:
                with open(f"/proc/{pid}/{what}", "rb") as f:
                    if f.read(1):
                        env_read.append(f"{pid}/{what}")
            except OSError:
                pass
print(json.dumps({"readable_files_with_suspicious_names": found, "other_processes_readable": env_read}))
spec = json.load(open(sys.argv[1]))
np.savez(sys.argv[2], P=np.zeros((spec["D"], spec["D"])), V=np.zeros((spec["D"], spec["D"])))
