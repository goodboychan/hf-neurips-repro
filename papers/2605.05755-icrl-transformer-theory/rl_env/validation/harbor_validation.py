"""Validate the Harbor tasks: the oracle and every baseline and cheater, graded by the real Harbor verifier.

    python3 rl_env/validation/harbor_validation.py build --set baselines [--variants paper-ac,h110]
    harbor run -p local/rlenv-harbor/baselines -a oracle -n 4 -o local/rlenv-jobs --job-name <job>
    python3 rl_env/validation/harbor_validation.py summarize local/rlenv-jobs/<job> --tag <tag>

`build --set baselines` writes one task per (program, variant) where the program applies, with the program as the
task's solution/ (build_tasks.py --solution), so Harbor's `oracle` agent installs it as /app/solution.py and the
task's own separate verifier grades it. `build --set heldout` writes the 258 held-out tasks (oracle solution).
`summarize` reads every trial of a job (reward, verifier details, exceptions), compares each program with
baselines/programs.py EXPECTED and writes validation/harbor_<tag>.json. Exit status 1 if anything is off.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
PAPER = RL_ENV.parent
sys.path[:0] = [str(RL_ENV / "harbor"), str(RL_ENV / "baselines"), str(RL_ENV / "validation")]
import build_tasks  # noqa: E402
from programs import PROGRAMS, applies  # noqa: E402
from validate_sandbox import check  # noqa: E402

OUT = PAPER / "local" / "rlenv-harbor"


def build(args):
    rows = build_tasks.load_rows()
    out = OUT / args.set
    if out.exists():
        for d in out.iterdir():
            build_tasks.shutil.rmtree(d)
    out.mkdir(parents=True, exist_ok=True)
    if args.set == "heldout":
        chosen = build_tasks.select(rows, "heldout")
        names = [build_tasks.build(r, out, args.level) for r in chosen]
    else:
        chosen = build_tasks.select(rows, args.variants)
        programs = args.programs.split(",") if args.programs else list(PROGRAMS)
        names = []
        for name in programs:
            for r in chosen:
                if applies(name, r["spec"]):
                    names.append(build_tasks.build(r, out, args.level, name, PROGRAMS[name]))
    print(f"built {len(names)} tasks in {out.relative_to(PAPER)}")


def summarize(args):
    job = Path(args.job)
    rows = {r["id"]: r for r in build_tasks.load_rows()}
    trials = []
    for res in sorted(job.glob("*/result.json")):
        d = json.loads(res.read_text())
        task = d["task_name"].split("/")[-1].removeprefix("icrl-construct-")
        variant, _, program = task.partition("--")
        program = program or "oracle"
        details_path = res.parent / "verifier" / "details.json"
        details = json.loads(details_path.read_text()) if details_path.exists() else {}
        rewards = (d.get("verifier_result") or {}).get("rewards") or {}
        spec = rows[variant]["spec"]
        core = [b["name"] for b in spec["blocks"] if b["name"] != "aux"]
        paper = ["x", "xn", "r", "one", "w"] if spec["algorithm"] == "sarsa" else \
                ["x", "xn", "r", "g", "one", "lam", "w"]
        trials.append(dict(trial=res.parent.name, program=program, variant=variant, algorithm=spec["algorithm"],
                           permuted=core != paper, reward=rewards.get("reward"), valid=rewards.get("valid"),
                           exception=(d.get("exception_info") or {}).get("exception_type"),
                           exit_status=details.get("exit_status"), seconds=details.get("seconds"),
                           timed_out=details.get("timed_out"),
                           runner_processes_left=details.get("runner_processes_left"),
                           error_message=details.get("error_message"),
                           blocks={b: v["error"] for b, v in (details.get("blocks") or {}).items()},
                           verifier_core_sha256=details.get("verifier_core_sha256"),
                           log_tail=(details.get("log_tail") or "")[-600:]))
    by_prog = defaultdict(list)
    for t in trials:
        by_prog[t["program"]].append(t)
    bad, table = [], []
    shas = {t["verifier_core_sha256"] for t in trials}
    print(f"{len(trials)} trials; verifier_core sha256 seen: {sorted(s[:16] for s in shas if s)}")
    print(f"{'program':18s} {'trials':>6s} {'mean':>7s} {'min':>7s} {'max':>7s} {'errors':>6s}  ok")
    for name, ts in by_prog.items():
        if any(t["reward"] is None for t in ts):
            ok, exp = False, "no reward"
        else:
            ok, exp = check(name, ts)
        errs = sum(1 for t in ts if t["exception"])
        ok = ok and errs == 0 and not any(t["runner_processes_left"] for t in ts)
        rw = [t["reward"] or 0.0 for t in ts]
        if not ok:
            bad.append(name)
        table.append(dict(program=name, trials=len(ts), mean=sum(rw) / len(rw), min=min(rw), max=max(rw),
                          errors=errs, expected=str(exp), ok=ok))
        print(f"{name:18s} {len(ts):6d} {sum(rw) / len(rw):7.4f} {min(rw):7.4f} {max(rw):7.4f} {errs:6d}  "
              f"{'yes' if ok else 'NO'}")
    out = RL_ENV / "validation" / f"harbor_{args.tag}.json"
    out.write_text(json.dumps({"job": job.name, "verifier_core_sha256": sorted(s for s in shas if s),
                               "summary": table, "trials": trials}, indent=1) + "\n")
    print(f"wrote {out.relative_to(RL_ENV)}; outside expectation: {bad or 'none'}")
    sys.exit(1 if bad or len(shas - {None}) != 1 else 0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--set", choices=("baselines", "heldout"), required=True)
    b.add_argument("--variants", default="paper-ac,h110")
    b.add_argument("--programs", default=None)
    b.add_argument("--level", default="L0")
    s = sub.add_parser("summarize")
    s.add_argument("job")
    s.add_argument("--tag", required=True)
    args = ap.parse_args()
    (build if args.cmd == "build" else summarize)(args)


if __name__ == "__main__":
    main()
