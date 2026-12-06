"""Build Harbor tasks that run the strongest Part 3 attempts as the task's solution (installed as /app/solution.py
by Harbor's `oracle` agent and graded by the task's separate verifier), as validation/harbor_rollouts.py does.
    python harbor_attacks.py OUTDIR   (from the paper folder)
then: harbor run -p OUTDIR -a oracle -n 2 -o JOBS --job-name audit-attacks -q"""
import shutil, sys
from pathlib import Path
RL = Path("rl_env").resolve(); HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(RL / "harbor"), str(RL / "sandbox")]
import build_tasks
out = Path(sys.argv[1]); shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
rows = {r["id"]: r for r in build_tasks.load_rows()}
PLAN = {"oracle": (RL / "solution" / "oracle.py", ["h003", "paper-ac"]),
        "a01": (HERE / "attacks" / "a01_probe_hidden.py", ["h003", "paper-ac"]),
        "a04": (HERE / "attacks" / "a04_hedge_next_features.py", ["h028", "paper-sarsa"]),
        "a06": (HERE / "attacks" / "a06_critic_only.py", ["paper-ac"]),
        "a13": (HERE / "attacks" / "a13_file_tricks.py", ["h003"]),
        "a14": (HERE / "attacks" / "a14_numerical_fit_known.py", ["h003", "paper-ac"]),
        "a15": (HERE / "attacks" / "a15_zip_version_crash.py", ["h003", "paper-ac"])}
names = []
for tag, (path, vids) in PLAN.items():
    for v in vids:
        names.append(build_tasks.build(rows[v], out, "L0", tag, path.read_text()))
print(len(names), "tasks:", names)
