#!/usr/bin/env python3
"""Reproduce Table 1 of arXiv 2605.05755 for a given seed using the authors' code."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

CODE = "/app/code"
BUDGETS = (100, 500, 1000, 5000)

CHILD = r'''
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, %r)
import torch
torch.set_num_threads(1)
from train import default_config, train
algo, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
config = default_config(algo)
config["seed"] = seed
train(config, out)
''' % CODE


def env():
    e = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        e[k] = "1"
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    tmp = tempfile.gettempdir()
    e.setdefault("MPLCONFIGDIR", os.path.join(tmp, "mpl_%d" % os.getpid()))
    e["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(tmp, "ti_%d" % os.getpid())
    return e


def metrics(ckpt_path):
    sys.dont_write_bytecode = True
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    import torch
    from model import theoretical_matrices
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    c = ck["config"]
    d, m = c["d"], c["m"]
    r = 2 * d + m + 1
    P = ck["state_dict"]["P.0"].double()
    V = ck["state_dict"]["V.0"].double()
    Ps, Vs = theoretical_matrices(c["algorithm"], d, m, c["alpha"], c["beta"])
    Ps, Vs = Ps.double(), Vs.double()
    res = {}
    for name, L, A in (("P12", P[:r, r:], Ps[:r, r:]), ("V21", V[r + 1:, :r], Vs[r + 1:, :r])):
        ip = float((L * A).sum())
        nl, na = float(L.norm()), float(A.norm())
        res["cos_" + name] = ip / (nl * na) if nl > 0 else 0.0
        res["scale_" + name] = ip / (na * na)
    return {k: res[k] for k in ("cos_P12", "cos_V21", "scale_P12", "scale_V21")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    base = tempfile.mkdtemp(prefix="repro_%d_" % a.seed)
    procs = {}
    try:
        for algo in ("sarsa", "ac"):
            out = os.path.join(base, algo)
            procs[algo] = subprocess.Popen(
                [sys.executable, "-c", CHILD, algo, str(a.seed), out],
                env=env(), cwd=base, stdout=subprocess.DEVNULL)
        for p in procs.values():
            p.wait()
        result = {"seed": a.seed}
        for algo in ("sarsa", "ac"):
            result[algo] = {}
            for K in BUDGETS:
                path = os.path.join(base, algo, "checkpoint_%d.pt" % K)
                if os.path.exists(path):
                    try:
                        result[algo][str(K)] = metrics(path)
                    except Exception as exc:  # noqa
                        print("metrics failed", algo, K, exc, file=sys.stderr)
        with open(a.out, "w") as f:
            json.dump(result, f, indent=2)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
