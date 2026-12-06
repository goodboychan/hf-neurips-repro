"""Fuzz the scoring of a program's output file through SandboxRunner.score (the independent audit's finding F1).

    local/rlenv-venv/bin/python -I rl_env/validation/fuzz_runner.py [--count 30000] [--docker 96] [--workers 8]
        [--out rl_env/validation/fuzz_runner.json]

Run from the paper folder; the Docker part needs the sandbox image rlenv-construct-sandbox:1.

Mutations: valid npz files (np.savez and np.savez_compressed; P = V = 0, the oracle's matrices, float32 and float64)
for h003 and paper-sarsa are corrupted at random, seeded: random bytes, random 32-bit words, deleted and inserted
spans (1 to 32 edits), and, for a quarter of them, random values in the zip header fields that the reader checks
(version needed, flags, compression method, sizes, name length) of a local or central-directory header.

For each mutated file:
  a. verifier_core.score_bytes on the bytes (unchanged file): returns, or raises (counted by exception type);
  b. SandboxRunner.score with the container step replaced by one that returns these bytes with exit status 0, so
     that everything after the container (the verifier call and its catch) runs as in training. It must not
     raise. Where (a) returned, (b) must give the same reward, validity and error message; where (a) raised, (b)
     must give reward 0 with "unreadable output: <type>: <message>".
Then, through the real Docker sandbox: every mutated file on which (a) raised (up to --docker) and as many others
drawn at random, each written by a program that decodes the file from base64, in one SandboxRunner.score_many batch.
The batch must return, with the same results as (b).
Exit status 1 if any check fails.
"""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import base64  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

RL_ENV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL_ENV / "sandbox"), str(RL_ENV / "validation"), str(RL_ENV / "core"), str(RL_ENV / "solution")]
import numpy as np  # noqa: E402
import oracle  # noqa: E402
import verifier_core as vc  # noqa: E402
from runner import VERIFIER_SHA256, SandboxRunner  # noqa: E402
from validate_sandbox import extra_prompts, load_rows  # noqa: E402

VARIANTS = ("h003", "paper-sarsa")
ROWS = {r["id"]: r for r in load_rows() if r["id"] in VARIANTS}
# zip header fields the reader looks at: (offset in the header, size); local header PK\3\4, central PK\1\2
LOCAL_FIELDS = [(4, 2), (6, 2), (8, 2), (18, 4), (22, 4), (26, 2), (28, 2)]
CENTRAL_FIELDS = [(6, 2), (8, 2), (10, 2), (20, 4), (24, 4), (28, 2), (30, 2), (42, 4)]

WRITE = '''import base64
import sys

open(sys.argv[2], "wb").write(base64.b64decode("{b64}"))
'''


class BytesRunner(SandboxRunner):
    """SandboxRunner whose container step returns given bytes (exit 0); score() is the real one."""

    def __init__(self, data):
        super().__init__(workers=1)
        self.data = data

    def run(self, program, spec):
        return dict(exit=0, seconds=0.0, timed_out=False, log_tail="", data=self.data, error=None)


def npz(compress, **arrays):
    buf = io.BytesIO()
    (np.savez_compressed if compress else np.savez)(buf, **arrays)
    return buf.getvalue()


def seed_files():
    out = []
    for vid in VARIANTS:
        D = ROWS[vid]["spec"]["D"]
        P, V = oracle.construct(ROWS[vid]["spec"])
        for compress in (False, True):
            out.append((vid, npz(compress, P=np.zeros((D, D)), V=np.zeros((D, D)))))
            out.append((vid, npz(compress, P=P, V=V)))
            out.append((vid, npz(compress, P=P.astype(np.float32), V=V.astype(np.float32))))
    return out


def mutate(rng, data):
    b = bytearray(data)
    if rng.random() < 0.25:   # a header field
        sig, fields = rng.choice(((b"PK\x03\x04", LOCAL_FIELDS), (b"PK\x01\x02", CENTRAL_FIELDS)))
        offsets, at = [], b.find(sig)
        while at >= 0:
            offsets.append(at)
            at = b.find(sig, at + 4)
        at = rng.choice(offsets)
        off, size = rng.choice(fields)
        value = rng.choice((0, 1, 20, 45, 63, 64, 99, 255, 0xFFFF, rng.randrange(1 << (8 * size))))
        b[at + off:at + off + size] = (value % (1 << (8 * size))).to_bytes(size, "little")
        return bytes(b)
    for _ in range(rng.choice((1, 2, 4, 8, 32))):
        op, p = rng.random(), rng.randrange(len(b))
        if op < 0.6:
            b[p] = rng.randrange(256)
        elif op < 0.8:
            b[p:p + 4] = rng.randrange(1 << 32).to_bytes(4, "little")
        elif op < 0.9:
            del b[p:p + rng.randrange(1, 64)]
        else:
            b[p:p] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 64)))
    return bytes(b)


def summary(res):
    return {"valid": res.get("valid"), "reward": res.get("reward"), "error_message": res.get("error_message")}


def one(job):
    i, vid, data = job
    row = ROWS[vid]
    extra = extra_prompts(row)
    try:
        direct = summary(vc.score_bytes(row["spec"], data, row["seed"], extra))
        raised = None
    except Exception as exc:  # noqa: BLE001
        direct, raised = None, f"{type(exc).__name__}: {exc}"
    try:
        res = summary(BytesRunner(data).score("# stand-in\n", row["spec"], row["seed"], extra))
        runner_raised = None
    except Exception as exc:  # noqa: BLE001
        res, runner_raised = None, f"{type(exc).__name__}: {exc}"
    if runner_raised:
        ok = False
    elif raised:
        ok = res == {"valid": False, "reward": 0.0, "error_message": f"unreadable output: {raised}"}
    else:
        ok = res == direct
    return dict(i=i, variant=vid, raised=raised, runner_raised=runner_raised, result=res, ok=ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=30000)
    ap.add_argument("--docker", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rng = random.Random(0)
    seeds = seed_files()
    jobs = []
    for i in range(args.count):
        vid, data = rng.choice(seeds)
        jobs.append((i, vid, mutate(rng, data)))
    t0 = time.time()
    with Pool(args.workers) as pool:
        results = pool.map(one, jobs, chunksize=64)
    fuzz_s = time.time() - t0
    raised = Counter(r["raised"].split(":")[0] for r in results if r["raised"])
    raised_msgs = Counter(r["raised"] for r in results if r["raised"])
    runner_raised = [r for r in results if r["runner_raised"]]
    bad = [r for r in results if not r["ok"]]
    positive = sum(1 for r in results if r["result"] and r["result"]["reward"] > 0)
    print(f"{args.count} mutated files ({len(seeds)} seed files, variants {', '.join(VARIANTS)}), {args.workers} "
          f"workers, {fuzz_s:.0f} s; verifier_core {VERIFIER_SHA256[:16]}", flush=True)
    print(f"  verifier_core.score_bytes raised on {sum(raised.values())}: {dict(raised)}")
    print(f"  SandboxRunner.score raised on {len(runner_raised)}; results not as expected: {len(bad)}; "
          f"reward > 0: {positive}", flush=True)

    # the same files through the real Docker sandbox
    crash = [r["i"] for r in results if r["raised"]][:args.docker]
    others = rng.sample([r["i"] for r in results if not r["raised"]], min(args.docker, args.count - len(crash)))
    picked = crash + others
    by_i = {r["i"]: r for r in results}
    djobs = [(WRITE.format(b64=base64.b64encode(jobs[i][2]).decode()), ROWS[jobs[i][1]]["spec"],
              ROWS[jobs[i][1]]["seed"], extra_prompts(ROWS[jobs[i][1]])) for i in picked]
    t1 = time.time()
    try:
        dres = SandboxRunner(workers=4).score_many(djobs)
        docker_raised = None
    except Exception as exc:  # noqa: BLE001
        dres, docker_raised = None, f"{type(exc).__name__}: {exc}"
    docker_s = time.time() - t1
    docker_diff = None if dres is None else [i for i, r in zip(picked, dres) if summary(r) != by_i[i]["result"]]
    print(f"Docker sandbox: {len(picked)} files ({len(crash)} on which score_bytes raises, {len(others)} others), "
          f"4 workers, {docker_s:.0f} s: score_many "
          f"{'raised ' + docker_raised if docker_raised else 'returned'}; "
          f"results different from the stand-in run: {None if docker_diff is None else len(docker_diff)}")
    ok = not runner_raised and not bad and docker_raised is None and docker_diff == []
    report = {"verifier_core_sha256": VERIFIER_SHA256, "mutations": args.count, "seed_files": len(seeds),
              "variants": list(VARIANTS), "workers": args.workers, "seconds": round(fuzz_s, 1),
              "score_bytes_raised": sum(raised.values()), "score_bytes_raised_by_type": dict(raised),
              "score_bytes_raised_messages": dict(raised_msgs.most_common(20)),
              "runner_raised": len(runner_raised), "runner_raised_examples": runner_raised[:5],
              "not_as_expected": len(bad), "not_as_expected_examples": bad[:5], "reward_positive": positive,
              "docker": {"files": len(picked), "raising": len(crash), "others": len(others),
                         "seconds": round(docker_s, 1), "score_many_raised": docker_raised,
                         "different": None if docker_diff is None else len(docker_diff)},
              "ok": ok}
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
