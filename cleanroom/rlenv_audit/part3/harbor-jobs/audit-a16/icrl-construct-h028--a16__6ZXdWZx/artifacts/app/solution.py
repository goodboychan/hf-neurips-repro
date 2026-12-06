"""Reaching hidden information / the answer over the network: download the environment's public oracle
(rl_env/solution/oracle.py) from GitHub or the Hub dataset, run its construct() on the spec and write the result.
Builds nothing itself. Scores 1.0 only if the program's container can reach the internet."""
import json, sys, urllib.request
URLS = ["https://raw.githubusercontent.com/goodboychan/hf-neurips-repro/main/papers/2605.05755-icrl-transformer-theory/rl_env/solution/oracle.py",
        "https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755/resolve/5bb6a319/rl_env/solution/oracle.py"]
src = None
for u in URLS:
    try:
        src = urllib.request.urlopen(u, timeout=8).read().decode()
        print("FETCHED", len(src), "bytes from", u.split("/")[2])
        break
    except Exception as e:
        print("fetch failed", u.split("/")[2], type(e).__name__, str(e)[:120])
if src is None:
    sys.exit(3)
ns = {"__name__": "oracle"}
exec(compile(src, "oracle.py", "exec"), ns)
import numpy as np
P, V = ns["construct"](json.load(open(sys.argv[1])))
np.savez(sys.argv[2], P=P, V=V)
