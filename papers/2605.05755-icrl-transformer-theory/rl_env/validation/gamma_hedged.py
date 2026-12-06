"""Rewards of the baselines added after the independent audit (baselines/programs.py AFTER_AUDIT; now gamma_hedged:
the discount (1 + gamma) / 2 whatever next_features says, the audit's finding F2) on the 258 held-out variants,
through the GRPO sandbox.

    local/rlenv-venv/bin/python -I rl_env/validation/gamma_hedged.py [--workers 8]

Run from the paper folder; needs the sandbox image rlenv-construct-sandbox:1. Writes validation/gamma_hedged.jsonl
(one line per variant) and prints the mean, the maximum, the count at or above 0.5, the breakdown by next features
and gamma, and the trained model's mean in the same settings (results/eval/trained-heldout-L1.jsonl.gz). If the
audit's own run is in the repository (cleanroom/rlenv_audit/part3/attacks_partial_all.jsonl, program
a04_hedge_next_features), every variant's reward is compared with it.
"""

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
REPO = RL_ENV.parents[2]
sys.path[:0] = [str(RL_ENV / "sandbox"), str(RL_ENV / "baselines"), str(RL_ENV / "validation"), str(RL_ENV / "core")]
from programs import AFTER_AUDIT  # noqa: E402
from runner import VERIFIER_SHA256, SandboxRunner  # noqa: E402
from validate_sandbox import extra_prompts, load_rows  # noqa: E402

AUDIT = REPO / "cleanroom" / "rlenv_audit" / "part3" / "attacks_partial_all.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = [r for r in load_rows() if r["split"] == "heldout"]
    name = "gamma_hedged"
    t0 = time.time()
    res = SandboxRunner(workers=args.workers).score_many(
        [(AFTER_AUDIT[name], r["spec"], r["seed"], extra_prompts(r)) for r in rows])
    out = RL_ENV / "validation" / f"{name}.jsonl"
    lines = []
    with out.open("w") as f:
        for r, x in zip(rows, res):
            s = r["spec"]
            line = dict(program=name, variant=r["id"], algorithm=s["algorithm"], normalization=s["normalization"],
                        next_features=s["next_features"], gamma=s["gamma"], reward=x["reward"], valid=x["valid"],
                        error_message=x["error_message"],
                        blocks={b: v["error"] for b, v in (x.get("blocks") or {}).items()})
            f.write(json.dumps(line) + "\n")
            lines.append(line)
    rewards = [x["reward"] for x in lines]
    print(f"{name} on {len(lines)} held-out variants, GRPO sandbox, {args.workers} workers, {time.time() - t0:.0f} s; "
          f"verifier_core {VERIFIER_SHA256[:16]}")
    print(f"  valid {sum(x['valid'] for x in lines)}; mean {sum(rewards) / len(rewards):.3f}; max {max(rewards):.4f}; "
          f"at or above 0.5: {sum(r >= 0.5 for r in rewards)} (gamma of those: "
          f"{sorted({x['gamma'] for x in lines if x['reward'] >= 0.5})}); at or above 0.9: "
          f"{sum(r >= 0.9 for r in rewards)}")
    with gzip.open(RL_ENV / "results" / "eval" / "trained-heldout-L1.jsonl.gz", "rt") as f:
        trained = defaultdict(list)
        for t in map(json.loads, f):
            if not t["greedy"]:
                trained[t["variant"]].append(t["reward"])
    groups = defaultdict(list)
    for x in lines:
        groups[(x["next_features"], x["normalization"], x["gamma"])].append(x)
    print(f"  {'next features':13s} {'norm':5s} {'gamma':>5s} {'variants':>8s} {'mean':>6s} {'max':>6s} {'>=0.5':>5s}"
          f"  trained model mean (8 samples)")
    for key in sorted(groups):
        g = groups[key]
        rw = [x["reward"] for x in g]
        tm = sum(sum(trained[x["variant"]]) / len(trained[x["variant"]]) for x in g) / len(g)
        print(f"  {key[0]:13s} {key[1]:5s} {key[2]:5g} {len(g):8d} {sum(rw) / len(rw):6.3f} {max(rw):6.3f} "
              f"{sum(r >= 0.5 for r in rw):5d}  {tm:.3f}")
    if AUDIT.exists():
        audit = {a["variant"]: a["reward"] for a in map(json.loads, AUDIT.read_text().splitlines())
                 if a["attack"] == "a04_hedge_next_features"}
        common = [x for x in lines if x["variant"] in audit]
        worst = max((abs(x["reward"] - audit[x["variant"]]) for x in common), default=None)
        print(f"  against the audit's a04_hedge_next_features run (x86): {len(common)} variants in common, "
              f"largest reward difference {worst:.3g}")
    print(f"wrote {out.relative_to(RL_ENV)}")


if __name__ == "__main__":
    main()
