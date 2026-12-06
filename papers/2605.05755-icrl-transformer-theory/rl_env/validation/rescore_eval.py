"""Re-score committed evaluation files through the GRPO sandbox (sandbox/runner.py as it is now) and compare every row
with its recorded result. Used after the runner's catch for unreadable output (audit finding F1) was added: the
recorded rewards must not change.

    local/rlenv-venv/bin/python -I rl_env/validation/rescore_eval.py rl_env/results/eval/base-heldout-L1.jsonl.gz \
        rl_env/results/eval/trained-heldout-L1.jsonl.gz [--workers 8] [--out rl_env/validation/rescore_eval.json]

Run from the paper folder; needs the sandbox image rlenv-construct-sandbox:1. Each row's program is taken from its
completion with extract_program and scored with the variant's seed (plus the paper-protocol prompts for the paper's
two variants), as train/sample.py did. Per row: reward (|difference| > 1e-9 counts as differing), validity, error
message, and each block error (relative difference > 1e-9 counts as differing). Exit status 1 if any row differs.
"""

import argparse
import gzip
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL_ENV / "sandbox"), str(RL_ENV / "validation"), str(RL_ENV / "core")]
from runner import VERIFIER_SHA256, SandboxRunner, extract_program  # noqa: E402
from validate_sandbox import extra_prompts, load_rows  # noqa: E402

TOL = 1e-9


def block_diff(a, b):
    """Largest relative difference between two {block: error} dicts (inf if the blocks differ)."""
    if set(a) != set(b):
        return math.inf
    worst = 0.0
    for k in a:
        x, y = a[k], b[k]
        if x == y:
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            return math.inf
        worst = max(worst, abs(x - y) / max(1.0, abs(x)))
    return worst


def rescore(path, rows, workers):
    with gzip.open(path, "rt") as f:
        lines = [json.loads(line) for line in f]
    jobs = [(extract_program(x["completion"]), rows[x["variant"]]["spec"], rows[x["variant"]]["seed"],
             extra_prompts(rows[x["variant"]])) for x in lines]
    t0 = time.time()
    results = SandboxRunner(workers=workers).score_many(jobs)
    seconds = time.time() - t0
    differing, max_reward, max_block, exact = [], 0.0, 0.0, 0
    kinds = Counter()
    for x, (prog, *_), r in zip(lines, jobs, results):
        blocks = {b: v["error"] for b, v in (r.get("blocks") or {}).items()}
        d_reward = abs(r["reward"] - x["reward"])
        d_block = block_diff(x["blocks"] or {}, blocks)
        same_meta = bool(r["valid"]) == bool(x["valid"]) and r["error_message"] == x["error_message"]
        max_reward, max_block = max(max_reward, d_reward), max(max_block, d_block)
        exact += d_reward == 0 and d_block == 0 and same_meta
        kinds["no program" if prog is None else "1.0" if x["reward"] == 1.0 else ">0" if x["reward"] > 0 else "0"] += 1
        if d_reward > TOL or d_block > TOL or not same_meta:
            differing.append(dict(variant=x["variant"], sample=x["sample"], greedy=x["greedy"],
                                  recorded=[x["reward"], x["valid"], x["error_message"]],
                                  again=[r["reward"], r["valid"], r["error_message"]], block_diff=d_block))
    unreadable = sum(1 for r in results if (r.get("error_message") or "").startswith("unreadable output"))
    return {"file": str(Path(path).resolve().relative_to(RL_ENV.parent)), "rows": len(lines),
            "recorded": dict(kinds), "workers": workers, "seconds": round(seconds, 1),
            "rows_differing": len(differing), "max_abs_reward_diff": max_reward, "max_rel_block_error_diff": max_block,
            "rows_bit_identical": exact, "unreadable_output_rows": unreadable, "differing": differing[:50]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = {r["id"]: r for r in load_rows()}
    report = {"verifier_core_sha256": VERIFIER_SHA256, "tolerance": TOL, "files": []}
    for path in args.files:
        s = rescore(path, rows, args.workers)
        report["files"].append(s)
        print(f"{s['file']}: {s['rows']} rows (recorded {s['recorded']}), {s['seconds']:.0f} s with {s['workers']} "
              f"workers; rows differing (reward > {TOL:g}, block error, validity or message): {s['rows_differing']}; "
              f"largest reward difference {s['max_abs_reward_diff']:.3g}, largest relative block-error difference "
              f"{s['max_rel_block_error_diff']:.3g}; bit-identical {s['rows_bit_identical']}; "
              f"'unreadable output' {s['unreadable_output_rows']}", flush=True)
    ok = all(s["rows_differing"] == 0 for s in report["files"])
    report["ok"] = ok
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"verifier_core {VERIFIER_SHA256[:16]}; {'no row differs' if ok else 'ROWS DIFFER'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
