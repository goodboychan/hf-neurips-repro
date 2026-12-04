"""Run the oracle and every deterministic baseline on every variant, without Docker, and score with verifier_core.

    local/rlenv-venv/bin/python -I rl_env/validation/validate_direct.py [--workers 8] [--programs a,b]

Each program (baselines/programs.py; not fit_adam and the cheaters, which validate_sandbox.py runs in the sandbox)
runs as `python3 -I program.py spec.json out.npz` in a fresh temporary directory on the host, then
verifier_core.score_bytes scores the file with the variant's hidden seed (plus the paper-protocol prompts for the
paper's two variants), exactly as the trainer does with the sandbox's output. These are this repository's own
programs, so no isolation is needed here; the sandbox path is checked by validate_sandbox.py.
Writes validation/direct.jsonl and prints a summary per program against programs.EXPECTED, split by algorithm.
Exit status 1 if a program is outside its expected range.
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"   # one BLAS thread per worker and per program (set before numpy is imported)

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

RL_ENV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL_ENV / "baselines"), str(RL_ENV / "core"), str(RL_ENV / "validation")]
import verifier_core as vc  # noqa: E402
from programs import EXPECTED, PROGRAMS, applies  # noqa: E402
from validate_sandbox import check, extra_prompts, load_rows  # noqa: E402

SKIP = {"fit_adam"} | {p for p in PROGRAMS if p.startswith("cheat_")}


def run(job):
    name, row = job
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "solution.py").write_text(PROGRAMS[name])
        (tmp / "spec.json").write_text(json.dumps(row["spec"]))
        t0 = time.monotonic()
        proc = subprocess.run([sys.executable, "-I", "solution.py", "spec.json", "out.npz"], cwd=tmp,
                              capture_output=True, text=True, timeout=60)
        seconds = time.monotonic() - t0
        out = tmp / "out.npz"
        data = out.read_bytes() if out.exists() else b""
    res = vc.score_bytes(row["spec"], data, row["seed"], extra_prompts(row))
    spec = row["spec"]
    core = [b["name"] for b in spec["blocks"] if b["name"] != "aux"]
    paper = ["x", "xn", "r", "one", "w"] if spec["algorithm"] == "sarsa" else ["x", "xn", "r", "g", "one", "lam", "w"]
    return dict(program=name, variant=row["id"], split=row["split"], algorithm=spec["algorithm"],
                permuted=core != paper, reward=res["reward"], valid=res["valid"], error_message=res["error_message"],
                blocks={b: v["error"] for b, v in (res["blocks"] or {}).items()}, exit=proc.returncode,
                seconds=round(seconds, 3), stderr=proc.stderr[-300:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--programs", default=None)
    args = ap.parse_args()
    rows = load_rows()
    names = args.programs.split(",") if args.programs else [p for p in PROGRAMS if p not in SKIP]
    jobs = [(n, r) for n in names for r in rows if applies(n, r["spec"])]
    t0 = time.time()
    print(f"{len(jobs)} runs ({len(names)} programs, {len(rows)} variants), {args.workers} workers", flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(run, jobs, chunksize=8)
    out = RL_ENV / "validation" / "direct.jsonl"
    with out.open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    by = defaultdict(list)
    for r in results:
        by[r["program"]].append(r)
    bad = []
    print(f"\n{'program':18s} {'algorithm':12s} {'runs':>5s} {'mean':>7s} {'min':>7s} {'max':>7s} {'valid':>6s}  "
          f"expected")
    for name in names:
        ok, exp = check(name, by[name])
        if not ok:
            bad.append(name)
        for algo in ("sarsa", "actor-critic"):
            rs = [r for r in by[name] if r["algorithm"] == algo]
            if rs:
                rw = [r["reward"] for r in rs]
                print(f"{name:18s} {algo:12s} {len(rs):5d} {np.mean(rw):7.4f} {min(rw):7.4f} {max(rw):7.4f} "
                      f"{sum(r['valid'] for r in rs):6d}  {exp}{'' if ok else '   <-- OUTSIDE'}")
    errs = [e for r in by.get("oracle", []) for e in r["blocks"].values()]
    if errs:
        print(f"\noracle: largest block error over all variants {max(errs):.2e}")
    errs = [e for r in by.get("float32", []) for e in r["blocks"].values()]
    if errs:
        print(f"float32 oracle: largest block error {max(errs):.2e}, median {np.median(errs):.2e}")
    print(f"\n{time.time() - t0:.0f} s; wrote {out.relative_to(RL_ENV)}; outside expectation: {bad or 'none'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
