"""Part 1: re-score committed evaluation outputs through the Docker sandbox (x86) and compare with recorded rewards.

    python rescore.py IN.jsonl.gz OUT.jsonl.gz [--workers 4] [--limit N]

Run from the paper folder with the repo's own modules (unchanged): extract_program and SandboxRunner from
rl_env/sandbox/runner.py, extra_prompts from rl_env/validation/validate_sandbox.py, seeds from variants.jsonl.
OUT keeps every input field, replaces "reward"/"valid"/"blocks"/"error_message" with the re-scored values and adds
"recorded_reward".
"""
import argparse, gzip, json, sys, time
from pathlib import Path

PAPER = Path.cwd()
RL_ENV = PAPER / "rl_env"
sys.path[:0] = [str(RL_ENV / "sandbox"), str(RL_ENV / "validation"), str(RL_ENV / "baselines"), str(RL_ENV / "core")]
from runner import SandboxRunner, extract_program, VERIFIER_SHA256  # noqa: E402
from validate_sandbox import extra_prompts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    rows = {r["id"]: r for r in map(json.loads, (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines())}
    with gzip.open(a.inp, "rt") as f:
        lines = [json.loads(l) for l in f]
    if a.limit:
        lines = lines[:a.limit]
    jobs = [(extract_program(x["completion"]), rows[x["variant"]]["spec"], rows[x["variant"]]["seed"],
             extra_prompts(rows[x["variant"]])) for x in lines]
    t0 = time.time()
    res = SandboxRunner(workers=a.workers).score_many(jobs)
    wall = time.time() - t0
    diffs, maxd = [], 0.0
    with gzip.open(a.out, "wt") as f:
        for x, (prog, *_), r in zip(lines, jobs, res):
            d = abs(r["reward"] - x["reward"])
            maxd = max(maxd, d)
            if d > 1e-9:
                diffs.append((x["variant"], x["sample"], x["greedy"], x["reward"], r["reward"], r.get("error_message")))
            y = dict(x, recorded_reward=x["reward"], reward=r["reward"], valid=r["valid"],
                     error_message=r["error_message"], has_program=prog is not None,
                     blocks={b: v["error"] for b, v in (r.get("blocks") or {}).items()},
                     run={k: v for k, v in (r.get("run") or {}).items() if k != "log_tail"})
            f.write(json.dumps(y) + "\n")
    print(json.dumps({"input": a.inp, "rows": len(lines), "wall_s": round(wall, 1), "workers": a.workers,
                      "verifier_core_sha256": VERIFIER_SHA256, "rows_differing_gt_1e-9": len(diffs),
                      "max_abs_diff": maxd, "differing": diffs[:50]}, indent=1))


if __name__ == "__main__":
    main()
