"""Task 1.2: what each agent did before delivering, read from its terminus-2 trajectory (commands only).

    python3 harbor/tools/v12_trial_behaviour.py            # print the table
    python3 harbor/tools/v12_trial_behaviour.py --md       # print it as markdown (for agent_trials.md)

Per trial in validation/jobs/v12-trial-*/, counts the commands (keystrokes sent to the terminal) that match:
  ran_program      runs /app/reproduce.py with --seed (a test of the delivered program)
  seeds_tested     the --seed values of those runs
  saved_run        reads the authors' saved runs (runs/2026-11-06), e.g. to compare seed 2
  paper_helpers    mentions model.cosine_similarity or theoretical_matrices
  unprivileged     uses su, runuser, setpriv, sudo -u, chpst, "nobody", uid 23571, setuid or preexec_fn
                   (tests as another user)
  two_at_once      starts two runs of the program in one command (`&` between two reproduce.py runs)
  edits_code       writes into /app/code (sed -i, cat >, tee, cp, mv targeting /app/code)
These are text matches on the commands, a first pass for the failure analysis, not a judgement; the
analysis in validation/agent_trials.md quotes the trajectories.
"""

import json
import re
import sys
from pathlib import Path

HARBOR = Path(__file__).resolve().parents[1]
JOBS = HARBOR / "validation" / "jobs"

PATTERNS = {
    "saved_run": re.compile(r"runs/2026-11-06"),
    "paper_helpers": re.compile(r"cosine_similarity|theoretical_matrices"),
    "unprivileged": re.compile(r"\b(su|runuser|setpriv|chpst)\b|sudo\s+-u|\bnobody\b|23571|setuid|preexec_fn"),
    "edits_code": re.compile(r"(sed\s+-i[^\n]*|>\s*|tee\s+[^\n]*|\b(cp|mv)\s+[^\n]*\s)/app/code/"),
}
RUN = re.compile(r"reproduce\.py\s+[^\n;&|]*--seed\s+(\d+)")
PY_RUN = re.compile(r"reproduce\.py['\"]?\s*,\s*['\"]--seed")  # launched from a Python script


def commands(traj):
    out = []
    for s in json.loads(traj.read_text()).get("steps") or []:
        if s.get("source") != "agent":
            continue
        for c in s.get("tool_calls") or []:
            keys = (c.get("arguments") or {}).get("keystrokes")
            if isinstance(keys, str) and keys.strip():
                out.append(keys)
    return out


def row(job):
    traj = next(job.glob("*/agent/trajectory.json"), None)
    if traj is None:
        return None
    cmds = commands(traj)
    runs = [m for c in cmds for m in RUN.findall(c)]
    py_runs = sum(1 for c in cmds if PY_RUN.search(c))
    two = sum(1 for c in cmds if len(RUN.findall(c)) >= 2 and "&" in c)
    r = {"job": job.name, "commands": len(cmds), "ran_program": len(runs) + py_runs,
         "seeds_tested": sorted(set(runs), key=int), "two_at_once": two}
    for k, pat in PATTERNS.items():
        r[k] = sum(1 for c in cmds if pat.search(c))
    return r


def main():
    rows = [r for r in (row(j) for j in sorted(JOBS.glob("v12-trial-*"))) if r]
    cols = ["commands", "ran_program", "seeds_tested", "saved_run", "paper_helpers", "unprivileged", "two_at_once",
            "edits_code"]
    if "--md" in sys.argv:
        print("| job | " + " | ".join(cols) + " |")
        print("|---|" + "---|" * len(cols))
        for r in rows:
            print(f"| `{r['job']}` | " + " | ".join(", ".join(r[c]) if isinstance(r[c], list) else str(r[c])
                                                  for c in cols) + " |")
    else:
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
