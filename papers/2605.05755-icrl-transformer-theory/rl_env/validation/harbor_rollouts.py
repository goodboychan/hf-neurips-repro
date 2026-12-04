"""Same reward through Harbor: re-grade a sample of a model's programs with the Harbor verifier (pre-registered).

    python3 rl_env/validation/harbor_rollouts.py build EVAL.jsonl[.gz] [--count 20]
    harbor run -p local/rlenv-harbor/rollouts -a oracle -n 4 -o local/rlenv-jobs --job-name <job>
    python3 rl_env/validation/harbor_rollouts.py compare EVAL.jsonl[.gz] local/rlenv-jobs/<job> --tag <tag>

`build` draws --count completions at random (seed 0) among the non-greedy completions of EVAL (a train/sample.py
file) that contain a program, adds the greedy completions of the paper's two variants, and writes one Harbor task
per completion: the variant's own task, with the completion's program (runner.extract_program, the same extraction
as in training) as solution/solution.py, installed as /app/solution.py by Harbor's `oracle` agent and graded by the
task's separate verifier. `compare` checks that each Harbor reward equals the sandbox reward of the same completion
to 6 decimals (Harbor rounds), and writes validation/harbor_rollouts_<tag>.json.
"""

import argparse
import gzip
import json
import random
import shutil
import sys
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
PAPER = RL_ENV.parent
sys.path[:0] = [str(RL_ENV / "harbor"), str(RL_ENV / "sandbox")]
import build_tasks  # noqa: E402
from runner import extract_program  # noqa: E402

OUT = PAPER / "local" / "rlenv-harbor" / "rollouts"


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def chosen(lines, count):
    pool = [i for i, x in enumerate(lines) if not x["greedy"] and x["has_program"]]
    picks = sorted(random.Random(0).sample(pool, min(count, len(pool))))
    picks += [i for i, x in enumerate(lines) if x["greedy"] and x["variant"].startswith("paper-") and x["has_program"]]
    return picks


def name_of(i, x):
    return f"r{i:05d}"


def build(args):
    lines = load(args.eval)
    rows = {r["id"]: r for r in build_tasks.load_rows()}
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    picks = chosen(lines, args.count)
    for i in picks:
        x = lines[i]
        build_tasks.build(rows[x["variant"]], OUT, x["level"], name_of(i, x), extract_program(x["completion"]))
    print(f"built {len(picks)} tasks in {OUT.relative_to(PAPER)}")


def compare(args):
    lines = load(args.eval)
    picks = chosen(lines, args.count)
    harbor = {}
    for res in Path(args.job).glob("*/result.json"):
        d = json.loads(res.read_text())
        name = d["task_name"].split("--")[-1]
        harbor[name] = ((d.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    out, same = [], 0
    for i in picks:
        x = lines[i]
        h = harbor.get(name_of(i, x))
        ok = h is not None and abs(h - round(x["reward"], 6)) < 1e-12
        same += ok
        out.append(dict(line=i, variant=x["variant"], greedy=x["greedy"], sandbox_reward=x["reward"],
                        harbor_reward=h, same=ok))
        print(f"{name_of(i, x)} {x['variant']:12s} sandbox {x['reward']:.6f}  harbor {h}  {'same' if ok else 'DIFFERENT'}")
    print(f"{same} of {len(picks)} identical")
    dest = RL_ENV / "validation" / f"harbor_rollouts_{args.tag}.json"
    dest.write_text(json.dumps({"eval": Path(args.eval).name, "job": Path(args.job).name, "identical": same,
                                "total": len(picks), "programs": out}, indent=1) + "\n")
    sys.exit(0 if same == len(picks) else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("eval")
    b.add_argument("--count", type=int, default=20)
    c = sub.add_parser("compare")
    c.add_argument("eval")
    c.add_argument("job")
    c.add_argument("--count", type=int, default=20)
    c.add_argument("--tag", required=True)
    args = ap.parse_args()
    (build if args.cmd == "build" else compare)(args)


if __name__ == "__main__":
    main()
