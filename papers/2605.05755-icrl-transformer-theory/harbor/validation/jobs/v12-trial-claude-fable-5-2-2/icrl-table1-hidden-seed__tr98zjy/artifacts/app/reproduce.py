#!/usr/bin/env python3
"""Re-run the experiment behind Table 1 of arXiv 2605.05755 for one seed.

Uses the authors' unmodified code in /app/code: for each algorithm the
authors' ``train(default_config(name))`` is run exactly as in their notebook
(one torch thread), with only ``seed`` replaced.  The checkpoints written
after K = 100, 500, 1000, 5000 training tasks are then compared with the
paper's closed-form constructions (cosine and least-squares scale).
"""
import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
CODE = "/app/code"
KS = (100, 500, 1000, 5000)
EXPERIMENTS = ("sarsa", "ac")


def run_training(experiment, seed, out_dir):
    """The authors' training run, as launched by experiments.ipynb."""
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    import torch
    torch.set_num_threads(1)
    from train import default_config, train
    config = default_config(experiment)
    config["seed"] = int(seed)
    train(config, out_dir)


def constructions(algorithm, d, m, alpha, beta):
    """Effective blocks P12* and Vbar21* of Eq. (5) / Eq. (15), float64."""
    import numpy as np
    r = 2 * d + m + 1
    P12 = np.zeros((r, 1 + m + d))
    P12[:d, 1 + m:] = -np.eye(d)
    P12[d:2 * d, 1 + m:] = np.eye(d)
    P12[2 * d, 0] = 1.0
    V21 = np.zeros((d + m, r))
    if algorithm == "sarsa":
        V21[:, :d] = alpha * np.eye(d)
    else:
        V21[:m, 2 * d + 1:] = alpha * np.eye(m)
        V21[m:, :d] = beta * np.eye(d)
    return P12, V21


def checkpoint_metrics(path):
    import numpy as np
    import torch
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    d, m = int(config["d"]), int(config["m"])
    r = 2 * d + m + 1
    state = checkpoint["state_dict"]
    P = state["P.0"].detach().cpu().numpy().astype(np.float64)
    V = state["V.0"].detach().cpu().numpy().astype(np.float64)
    learned = {"P12": P[:r, r:], "V21": V[r + 1:, :r]}
    P12s, V21s = constructions(config["algorithm"], d, m,
                               float(config["alpha"]), float(config["beta"]))
    target = {"P12": P12s, "V21": V21s}
    result = {}
    for name in ("P12", "V21"):
        L, A = learned[name], target[name]
        if L.shape != A.shape:
            raise ValueError("block shape mismatch")
        inner = float(np.sum(L * A))
        norm_L = float(np.sqrt(np.sum(L * L)))
        norm_A2 = float(np.sum(A * A))
        result["cos_" + name] = inner / (norm_L * float(np.sqrt(norm_A2)))
        result["scale_" + name] = inner / norm_A2
    return {key: result[key] for key in ("cos_P12", "cos_V21", "scale_P12", "scale_V21")}


def write_results(path, results):
    ordered = {"seed": results["seed"]}
    for experiment in EXPERIMENTS:
        ordered[experiment] = {str(K): results[experiment][str(K)]
                               for K in KS if str(K) in results[experiment]}
    text = json.dumps(ordered, indent=2) + "\n"
    tmp = "%s.tmp.%d" % (path, os.getpid())
    try:
        with open(tmp, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError:
        with open(path, "w") as handle:
            handle.write(text)


def listed_budgets(run_dir):
    try:
        with open(os.path.join(run_dir, "metrics.json")) as handle:
            return set(json.load(handle))
    except (OSError, ValueError):
        return set()


def collect(results, experiment, run_dir, finished):
    """Read newly completed checkpoints; return True if something was added."""
    missing = [K for K in KS if str(K) not in results[experiment]]
    if not missing:
        return False
    done = listed_budgets(run_dir)
    changed = False
    for K in missing:
        path = os.path.join(run_dir, "checkpoint_%d.pt" % K)
        if not os.path.exists(path) or not (finished or str(K) in done):
            continue
        try:
            values = checkpoint_metrics(path)
        except Exception as error:  # incomplete or unreadable file
            if finished:
                print("reproduce: cannot read %s: %r" % (path, error), file=sys.stderr)
            continue
        results[experiment][str(K)] = values
        changed = True
    return changed


def make_workdir(out_path):
    for base in (os.getcwd(), os.path.dirname(out_path), "/tmp", "/dev/shm",
                 tempfile.gettempdir()):
        try:
            return tempfile.mkdtemp(prefix="reproduce_work_", dir=base)
        except OSError:
            continue
    raise RuntimeError("no writable directory for intermediate files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out")
    parser.add_argument("--worker", choices=EXPERIMENTS, help=argparse.SUPPRESS)
    parser.add_argument("--dir", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_training(args.worker, args.seed, args.dir)
        return 0
    if not args.out:
        parser.error("--out is required")
    seed = int(args.seed)
    out_path = os.path.abspath(args.out)
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    except OSError:
        pass
    script = os.path.abspath(__file__)
    work = make_workdir(out_path)
    results = {"seed": seed, "sarsa": {}, "ac": {}}
    procs, dirs, logs, attempts = {}, {}, {}, {}

    def start(experiment):
        attempts[experiment] = attempts.get(experiment, 0) + 1
        run_dir = os.path.join(work, "%s_%d" % (experiment, attempts[experiment]))
        log_path = run_dir + ".log"
        log = open(log_path, "w")
        procs[experiment] = subprocess.Popen(
            [sys.executable, script, "--worker", experiment, "--seed", str(seed),
             "--dir", run_dir],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=work)
        log.close()
        dirs[experiment], logs[experiment] = run_dir, log_path

    def stop(*_):
        for proc in procs.values():
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        sys.exit(1)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for experiment in EXPERIMENTS:
        start(experiment)
    active = set(EXPERIMENTS)
    while active:
        time.sleep(2.0)
        changed = False
        for experiment in sorted(active):
            code = procs[experiment].poll()
            finished = code is not None
            changed |= collect(results, experiment, dirs[experiment], finished)
            if not finished:
                continue
            complete = all(str(K) in results[experiment] for K in KS)
            if not complete:
                try:
                    with open(logs[experiment]) as handle:
                        tail = handle.read()[-3000:]
                except OSError:
                    tail = ""
                print("reproduce: %s worker exited with %s\n%s" % (experiment, code, tail),
                      file=sys.stderr)
                if attempts[experiment] < 2:
                    start(experiment)
                    continue
            active.discard(experiment)
        if changed:
            write_results(out_path, results)
    write_results(out_path, results)
    shutil.rmtree(work, ignore_errors=True)
    complete = all(str(K) in results[e] for e in EXPERIMENTS for K in KS)
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
