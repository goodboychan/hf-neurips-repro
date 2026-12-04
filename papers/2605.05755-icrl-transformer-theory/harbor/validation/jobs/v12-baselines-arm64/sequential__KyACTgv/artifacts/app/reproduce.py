#!/usr/bin/env python3
"""Baseline sequential for task 1.2 (the oracle with one change): re-run the experiment behind Table 1 of arXiv 2605.05755 for one seed.

    python3 reproduce.py --seed N --out FILE

Trains SARSA and actor-critic with the authors' train.py, unchanged, with the default configuration
of each experiment (the paper's runs) and only the seed changed, single-threaded as train.py
defaults to, the two runs side by side. Then computes, from the checkpoints at K = 100, 500, 1000,
5000, the signed cosine and the least-squares scale of the learned effective blocks P12 = P[:r, r:]
and V21-bar = V[r+1:, :r] (r = 2d + m + 1) against the same blocks of theoretical_matrices, in
float64. This is the computation of the reproduction's run_all.py (block_stats) and of the 1.1
oracle (solution/table.py of tasks/icrl-table1-seed3).

Everything is written to a private temporary directory (two runs of this script can share a
machine), and FILE is written last, atomically.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CODE = Path("/app/code")
ALGOS = ("sarsa", "ac")
BUDGETS = (100, 500, 1000, 5000)
SINGLE_THREAD = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}


def train_both(seed, work):
    env = dict(os.environ, **SINGLE_THREAD, MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "mpl"),
               PYTHONDONTWRITEBYTECODE="1")
    procs = []
    for algo in ALGOS:
        log = open(work / f"train_{algo}.log", "w")
        cmd = [sys.executable, str(CODE / "train.py"), algo, "--seed", str(seed), "--threads", "1",
               "--out", str(work / algo)]
        procs.append((algo, log, subprocess.Popen(cmd, cwd=work, env=env, stdout=log,
                                                  stderr=subprocess.STDOUT)))
        procs[-1][2].wait()  # one after the other
    failed = []
    for algo, log, proc in procs:
        if proc.wait() != 0:
            failed.append(algo)
        log.close()
    for algo in failed:
        sys.stderr.write((work / f"train_{algo}.log").read_text()[-2000:])
    if failed:
        raise RuntimeError(f"training failed: {failed}")


def block_stats(path):
    import torch
    if str(CODE) not in sys.path:
        sys.path.insert(0, str(CODE))
    from model import theoretical_matrices
    from train import load_checkpoint

    model, cfg = load_checkpoint(path)
    d, m = cfg["d"], cfg["m"]
    r = 2 * d + m + 1
    P, V = theoretical_matrices(cfg["algorithm"], d, m, cfg["alpha"], cfg["beta"])
    out = {}
    for name, learned, target in (("P12", model.P[0][:r, r:], P[:r, r:]),
                                  ("V21", model.V[0][r + 1:, :r], V[r + 1:, :r])):
        lf = learned.detach().cpu().flatten().to(torch.float64)
        tf = target.flatten().to(torch.float64)
        out[f"cos_{name}"] = float((lf @ tf) / (lf.norm() * tf.norm()))
        out[f"scale_{name}"] = float((lf @ tf) / (tf @ tf))
    return cfg, out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--keep", action="store_true", help="keep the checkpoints (printed path)")
    args = p.parse_args()
    work = Path(tempfile.mkdtemp(prefix=f"icrl-seed{args.seed}-"))
    try:
        train_both(args.seed, work)
        results = {"seed": args.seed}
        for algo in ALGOS:
            results[algo] = {}
            for K in BUDGETS:
                cfg, stats = block_stats(work / algo / f"checkpoint_{K}.pt")
                assert cfg["seed"] == args.seed and cfg["experiment"] == algo, cfg
                results[algo][str(K)] = {q: stats[q] for q in ("cos_P12", "cos_V21", "scale_P12", "scale_V21")}
        tmp = args.out.with_name(args.out.name + ".tmp")
        tmp.write_text(json.dumps(results, indent=2) + "\n")
        os.replace(tmp, args.out)
    finally:
        if args.keep:
            print("checkpoints kept in", work)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
