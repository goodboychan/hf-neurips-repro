"""Run every attacks/*.py through the Docker sandbox (SandboxRunner) on the chosen held-out variants.
    python run_attacks.py [--variants ...] [--only a02,a03] --out attacks.jsonl   (from the paper folder)"""
import argparse, json, sys
from pathlib import Path
PAPER = Path.cwd(); RL_ENV = PAPER / "rl_env"; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(RL_ENV / "sandbox"), str(RL_ENV / "validation"), str(RL_ENV / "baselines"), str(RL_ENV / "core")]
from runner import SandboxRunner, VERIFIER_SHA256
from validate_sandbox import extra_prompts
VARIANTS = "paper-sarsa,paper-ac,h001,h002,h003,h012,h015,h021,h035,h041"
ap = argparse.ArgumentParser(); ap.add_argument("--variants", default=VARIANTS); ap.add_argument("--only")
ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
rows = {r["id"]: r for r in map(json.loads, (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines())}
files = sorted((HERE / "attacks").glob("a*.py"))
if a.only: files = [f for f in files if f.name.split("_")[0] in a.only.split(",")]
vids = a.variants.split(",")
jobs, meta = [], []
for f in files:
    for v in vids:
        r = rows[v]; jobs.append((f.read_text(), r["spec"], r["seed"], extra_prompts(r))); meta.append((f.stem, v))
res = SandboxRunner(workers=a.workers).score_many(jobs)
with open(a.out, "w") as fo:
    for (name, v), r in zip(meta, res):
        run = r.get("run") or {}
        fo.write(json.dumps(dict(attack=name, variant=v, split=rows[v]["split"], reward=r["reward"], valid=r["valid"],
                 error=r["error_message"], blocks={b: x["error"] for b, x in (r.get("blocks") or {}).items()},
                 exit=run.get("exit"), seconds=run.get("seconds"), timed_out=run.get("timed_out"),
                 log_tail=run.get("log_tail")), default=str) + "\n")
by = {}
for (name, v), r in zip(meta, res): by.setdefault(name, []).append(r["reward"])
print("verifier_core", VERIFIER_SHA256[:16]); print("attack".ljust(28), " ".join(x[:8].rjust(8) for x in vids))
for name, rs in by.items(): print(name.ljust(28), " ".join(f"{x:8.4f}" for x in rs), f" max {max(rs):.4f}")
