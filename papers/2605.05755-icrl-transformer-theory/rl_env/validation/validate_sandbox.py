"""Score the oracle, every baseline and every cheater through the GRPO sandbox (the training-time runner).

    python rl_env/validation/validate_sandbox.py [--programs a,b] [--variants all|heldout|sample] [--workers 16]

Each program runs in its own sandbox container (sandbox/runner.py) on each variant where it applies
(baselines/programs.py APPLIES), and is scored by verifier_core with the variant's hidden seed (plus the
paper-protocol prompts for the paper's two variants). Defaults: the oracle on all 1,282 variants, every other
program on VALIDATION_SAMPLE (validate_direct.py runs the deterministic baselines on all variants without Docker).
Writes validation/sandbox_<tag>.jsonl (one line per run) and prints a summary per program against
programs.EXPECTED. Exit status 1 if a program is outside its expected range.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RL_ENV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL_ENV / "sandbox"), str(RL_ENV / "baselines"), str(RL_ENV / "core")]
from programs import EXPECTED, PROGRAMS, applies  # noqa: E402
from runner import VERIFIER_SHA256, SandboxRunner  # noqa: E402

VALIDATION_SAMPLE = ("paper-sarsa", "paper-ac", "h001", "h002", "h010", "h021", "h110", "t0001", "t0018", "t0100")


def load_rows():
    return [json.loads(line) for line in (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines()]


def extra_prompts(row):
    if row["id"].startswith("paper-"):
        return np.load(RL_ENV / "variants" / "paper_prompts" / f"{row['id']}.npy", allow_pickle=False)
    return None


SPECS = {r["id"]: r["spec"] for r in map(json.loads, (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines())}


def expected_range(name, vid):
    """(low, high) that the program's reward on variant vid must lie in, or None (only measured)."""
    exp = EXPECTED.get(name)
    if isinstance(exp, (int, float)):
        return (exp, exp)
    if isinstance(exp, tuple):
        return exp
    if callable(exp):
        return exp(SPECS[vid], vid)
    return None


def check(name, rows):
    """Compare a program's rewards (rows with "variant" and "reward") with EXPECTED; returns (ok, description)."""
    exp = EXPECTED.get(name)
    ok = True
    for r in rows:
        lim = expected_range(name, r["variant"])
        if lim is not None and not (lim[0] - 1e-9 <= r["reward"] <= lim[1] + 1e-9):
            ok = False
    return ok, ("conditional" if callable(exp) else exp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", default=None)
    ap.add_argument("--variants", default=None, help="all, heldout, sample, or comma-separated ids")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="run")
    args = ap.parse_args()
    rows = load_rows()
    by_id = {r["id"]: r for r in rows}
    names = args.programs.split(",") if args.programs else list(PROGRAMS)
    jobs, meta = [], []
    for name in names:
        if args.variants in (None, "auto"):
            chosen = rows if name == "oracle" else [by_id[i] for i in VALIDATION_SAMPLE]
        elif args.variants == "all":
            chosen = rows
        elif args.variants == "heldout":
            chosen = [r for r in rows if r["split"] == "heldout"]
        elif args.variants == "sample":
            chosen = [by_id[i] for i in VALIDATION_SAMPLE]
        else:
            chosen = [by_id[i] for i in args.variants.split(",")]
        for row in chosen:
            if applies(name, row["spec"]):
                jobs.append((PROGRAMS[name], row["spec"], row["seed"], extra_prompts(row)))
                core = [b["name"] for b in row["spec"]["blocks"] if b["name"] != "aux"]
                paper = ["x", "xn", "r", "one", "w"] if row["spec"]["algorithm"] == "sarsa" else \
                        ["x", "xn", "r", "g", "one", "lam", "w"]
                meta.append(dict(program=name, variant=row["id"], split=row["split"],
                                 algorithm=row["spec"]["algorithm"], permuted=core != paper))
    t0 = time.time()
    print(f"{len(jobs)} runs ({len(names)} programs), {args.workers} workers; verifier_core {VERIFIER_SHA256[:16]}",
          flush=True)
    results = SandboxRunner(workers=args.workers).score_many(jobs)
    out = RL_ENV / "validation" / f"sandbox_{args.tag}.jsonl"
    by_prog = defaultdict(list)
    with out.open("w") as f:
        for m, r in zip(meta, results):
            run = r.get("run") or {}
            line = dict(m, reward=r["reward"], valid=r["valid"], error_message=r["error_message"],
                        blocks={b: v["error"] for b, v in (r.get("blocks") or {}).items()},
                        exit=run.get("exit"), seconds=run.get("seconds"), timed_out=run.get("timed_out"),
                        log_tail=(run.get("log_tail") or "")[-1500:])
            f.write(json.dumps(line) + "\n")
            by_prog[m["program"]].append(line)
    bad = []
    print(f"\n{'program':18s} {'runs':>5s} {'mean':>7s} {'min':>7s} {'max':>7s} {'valid':>6s}  expected            ok")
    for name in names:
        rs = by_prog.get(name, [])
        if not rs:
            continue
        rw = [r["reward"] for r in rs]
        ok, exp = check(name, rs)
        if not ok:
            bad.append(name)
        print(f"{name:18s} {len(rs):5d} {np.mean(rw):7.4f} {min(rw):7.4f} {max(rw):7.4f} "
              f"{sum(r['valid'] for r in rs):6d}  {str(exp):18s}  {'yes' if ok else 'NO'}")
    print(f"\n{time.time() - t0:.0f} s; wrote {out.relative_to(RL_ENV)}; outside expectation: {bad or 'none'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
