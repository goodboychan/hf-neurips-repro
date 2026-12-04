#!/usr/bin/env python3
"""Re-run the experiment behind Table 1 of arXiv 2605.05755 for one seed.

Usage: python3 /app/reproduce.py --seed N --out FILE

The SARSA and actor-critic transformers are trained with the authors'
unmodified code in /app/code (train.train on train.default_config with only
`seed` replaced, one torch thread, as in the authors' notebook).  The two
trainings run in two worker processes; the parent turns every checkpoint into
the Table 1 quantities as soon as it is written.
"""
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

CODE = "/app/code"
KS = (100, 500, 1000, 5000)
ALGS = ("sarsa", "ac")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
MAX_ATTEMPTS = 2


def log(*a):
    try:
        print("[reproduce]", *a, file=sys.stderr, flush=True)
    except Exception:
        pass


def run_worker(name, seed, out):
    """Train one experiment exactly as the authors' notebook does."""
    for var in THREAD_VARS:
        os.environ[var] = "1"
    sys.path.insert(0, CODE)
    import torch
    torch.set_num_threads(1)
    from train import default_config, train
    config = default_config(name)
    config["seed"] = seed
    train(config, out)


def constructions(algorithm, d, m, alpha, beta):
    """Effective blocks P12* and Vbar21* of Eq. (5) / Eq. (15)."""
    import numpy as np
    r, D = 2 * d + m + 1, 3 * d + 2 * m + 2
    P12 = np.zeros((r, D - r))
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


def checkpoint_metrics(path, K):
    import numpy as np
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if int(ckpt["tasks_completed"]) != K:
        raise ValueError("unexpected checkpoint")
    c = ckpt["config"]
    d, m = int(c["d"]), int(c["m"])
    r = 2 * d + m + 1
    P = ckpt["state_dict"]["P.0"].detach().to(torch.float64).numpy()
    V = ckpt["state_dict"]["V.0"].detach().to(torch.float64).numpy()
    learned = {"P12": P[:r, r:], "V21": V[r + 1:, :r]}
    A_P, A_V = constructions(c["algorithm"], d, m, float(c["alpha"]), float(c["beta"]))
    target = {"P12": A_P, "V21": A_V}
    result = {}
    for key in ("P12", "V21"):
        L, A = learned[key], target[key]
        if L.shape != A.shape:
            raise ValueError("block shape mismatch")
        inner = float(np.sum(L * A))
        norm_L = float(np.sqrt(np.sum(L * L)))
        norm_A2 = float(np.sum(A * A))
        result["cos_" + key] = inner / (norm_L * math.sqrt(norm_A2))
        result["scale_" + key] = inner / norm_A2
    ordered = {k: result[k] for k in ("cos_P12", "cos_V21", "scale_P12", "scale_V21")}
    if not all(math.isfinite(v) for v in ordered.values()):
        raise ValueError("non-finite metric")
    return ordered


def write_results(path, results):
    ordered = {"seed": results["seed"]}
    for name in ALGS:
        ordered[name] = {str(K): results[name][str(K)] for K in KS if str(K) in results[name]}
    data = json.dumps(ordered, indent=2) + "\n"
    tmp = "%s.tmp%d" % (path, os.getpid())
    try:
        with open(tmp, "w") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        with open(path, "w") as f:
            f.write(data)


def make_workdir(out):
    for base in ("/tmp", "/dev/shm", os.path.dirname(out), os.getcwd()):
        try:
            return tempfile.mkdtemp(prefix="reproduce_", dir=base)
        except OSError:
            continue
    raise RuntimeError("no writable work directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--worker", choices=ALGS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker, args.seed, args.out)
        return 0

    for var in THREAD_VARS:
        os.environ[var] = "1"
    out = os.path.abspath(args.out)
    results = {"seed": args.seed, "sarsa": {}, "ac": {}}
    workdir = make_workdir(out)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = workdir
    script = os.path.abspath(__file__)
    procs, dirs, attempts, logs = {}, {}, {}, {}

    def launch(name):
        attempts[name] = attempts.get(name, 0) + 1
        dirs[name] = os.path.join(workdir, "%s_%d" % (name, attempts[name]))
        logs[name] = dirs[name] + ".log"
        with open(logs[name], "w") as logfile:
            procs[name] = subprocess.Popen(
                [sys.executable, script, "--worker", name, "--seed", str(args.seed),
                 "--out", dirs[name]],
                stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT,
                env=env, cwd=workdir)

    def stop_children():
        for p in procs.values():
            if p.poll() is None:
                try:
                    p.kill()
                except OSError:
                    pass

    def on_signal(signum, frame):
        stop_children()
        try:
            write_results(out, results)
        finally:
            os._exit(1)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, on_signal)
        except (OSError, ValueError):
            pass

    def collect(name, final=False):
        changed = False
        for K in KS:
            if str(K) in results[name]:
                continue
            path = os.path.join(dirs[name], "checkpoint_%d.pt" % K)
            if not os.path.exists(path):
                continue
            if not final:
                # metrics.json is written after the checkpoint is complete.
                try:
                    with open(os.path.join(dirs[name], "metrics.json")) as f:
                        if str(K) not in json.load(f):
                            continue
                except (OSError, ValueError):
                    continue
            try:
                results[name][str(K)] = checkpoint_metrics(path, K)
                changed = True
                log(name, "K=%d" % K, json.dumps(results[name][str(K)]))
            except Exception as error:  # incomplete file: try again later
                if final:
                    log(name, "K=%d unreadable: %r" % (K, error))
        return changed

    started = time.time()
    try:
        write_results(out, results)
        for name in ALGS:
            launch(name)
        while True:
            changed, running = False, False
            for name in ALGS:
                finished = procs[name].poll() is not None
                changed |= collect(name, final=finished)
                missing = [K for K in KS if str(K) not in results[name]]
                if finished and missing:
                    try:
                        with open(logs[name]) as f:
                            tail = f.read()[-2000:]
                    except OSError:
                        tail = ""
                    if attempts[name] < MAX_ATTEMPTS:
                        log(name, "worker exited with", procs[name].returncode,
                            "missing", missing, "- retrying\n" + tail)
                        launch(name)
                        finished = False
                    elif not results[name].get("_reported"):
                        log(name, "worker failed; missing", missing, "\n" + tail)
                        results[name]["_reported"] = True
                running |= not finished
            if changed:
                write_results(out, results)
            if not running:
                break
            time.sleep(1.0)
        write_results(out, results)
    finally:
        stop_children()
        shutil.rmtree(workdir, ignore_errors=True)
    log("done in %.1f s" % (time.time() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
