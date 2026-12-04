"""Run the planned agent trials one at a time, with the stop rules of the trial plan.

    python3 harbor/tools/run_trials.py --jobs-dir DIR --batch-cap USD [--dry-run] [--only MODEL ...]

For each planned trial (PLAN below, in order) whose job is not yet saved in validation/jobs/:
  1. waits while the 5-minute load average is above 18; stops if available memory is below 20 GiB;
  2. runs `harbor run ... -a terminus-2 -m MODEL --ak max_turns=100 -n 1 -k 1 --max-retries 0`, with
     the API keys loaded from the key file inside that command only (never read by this script);
  3. saves the job with tools/save_job.py (scrub + secrets check; a failed check stops the batch);
  4. stops if the trial cost more than twice its estimate, or the batch total passes --batch-cap.
Every trial is kept, whatever its result; nothing is re-run. Progress lines go to stdout and to
validation/trials_run.log (no paths, no keys).
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HARBOR = Path(__file__).resolve().parents[1]
JOBS_SAVED = HARBOR / "validation" / "jobs"
RUN_LOG = HARBOR / "validation" / "trials_run.log"
KEYS_FILE = Path(os.environ.get("AGENT_KEYS_FILE", Path.home() / ".config" / "hf-neurips-repro" / "agent-keys.env"))
TASK = "tasks/icrl-table1-seed3"
FLAGS = ["-a", "terminus-2", "--ak", "max_turns=100", "-n", "1", "-k", "1", "--max-retries", "0", "-q"]

# Per-trial cost estimate (USD) used by the 2x stop rule: 3x the pilot's token profile at each model's
# price, at least $0.10 (see the README plan).
ESTIMATE = {
    "anthropic/claude-haiku-5-5": 0.10,
    "openai/gpt-6-luna": 0.10,
    "anthropic/claude-sonnet-5-5": 0.35,
    "openai/gpt-6.2-sol": 0.30,
    "anthropic/claude-opus-5-5": 0.65,
    "anthropic/claude-fable-5-2": 1.20,
    "openai/gpt-6.2-astra": 1.20,
}
PLAN = [(m, i) for m, n in [
    ("anthropic/claude-sonnet-5-5", (1,)),  # the pilot
    ("anthropic/claude-haiku-5-5", (1, 2, 3)),
    ("openai/gpt-6-luna", (1, 2, 3)),
    ("anthropic/claude-sonnet-5-5", (2, 3)),
    ("openai/gpt-6.2-sol", (1, 2, 3)),
    ("anthropic/claude-opus-5-5", (1, 2, 3)),
    ("anthropic/claude-fable-5-2", (1, 2, 3)),
    ("openai/gpt-6.2-astra", (1, 2, 3)),
] for i in n]


def job_name(model, i):
    return f"trial-{model.split('/', 1)[1]}-{i}"


def log(msg):
    line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
    print(line, flush=True)
    with RUN_LOG.open("a") as f:
        f.write(line + "\n")


def load5():
    return float(Path("/proc/loadavg").read_text().split()[1])


def avail_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    return 0.0


def trial_result(job_dir):
    trials = [p for p in job_dir.iterdir() if p.is_dir()]
    if len(trials) != 1:
        return None
    path = trials[0] / "result.json"
    return json.loads(path.read_text()) if path.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs-dir", type=Path, required=True)
    ap.add_argument("--batch-cap", type=float, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    todo = [(m, i) for m, i in PLAN if not (JOBS_SAVED / job_name(m, i)).exists()
            and (args.only is None or m in args.only)]
    log(f"batch start: {len(todo)} trials, cap ${args.batch_cap:.2f}: " + ", ".join(job_name(m, i) for m, i in todo)
        + (" (dry run)" if args.dry_run else ""))
    if args.dry_run:
        return
    spent = 0.0
    for model, i in todo:
        name = job_name(model, i)
        while load5() > 18:
            log(f"waiting: 5-min load {load5():.1f} > 18")
            time.sleep(60)
        if avail_gib() < 20:
            log(f"STOP before {name}: available memory {avail_gib():.0f} GiB < 20")
            sys.exit(2)
        log(f"start {name} (load5 {load5():.1f}, available {avail_gib():.0f} GiB)")
        harbor = " ".join(shlex.quote(x) for x in
                          ["harbor", "run", "-p", TASK, "-m", model, *FLAGS, "-o", str(args.jobs_dir), "--job-name", name])
        console = args.jobs_dir / f"{name}.console.log"
        cmd = f"set -a; . {shlex.quote(str(KEYS_FILE))}; set +a; exec {harbor} > {shlex.quote(str(console))} 2>&1"
        rc = subprocess.run(["bash", "-c", cmd], cwd=HARBOR).returncode
        job_dir = args.jobs_dir / name
        r = trial_result(job_dir) if job_dir.is_dir() else None
        if r is None:
            log(f"STOP after {name}: harbor exit {rc}, no trial result")
            sys.exit(3)
        rewards = (r.get("verifier_result") or {}).get("rewards") or {}
        cost = (r.get("agent_result") or {}).get("cost_usd") or 0.0
        exc = (r.get("exception_info") or {}).get("exception_type")
        spent += cost
        log(f"done {name}: reward {rewards.get('reward')}, cost ${cost:.3f}, exception {exc}, "
            f"batch total ${spent:.2f}")
        saved = subprocess.run([sys.executable, "-I", str(HARBOR / "tools" / "save_job.py"), str(job_dir), name],
                               capture_output=True, text=True)
        out = (saved.stdout.strip() or saved.stderr.strip()).splitlines() or ["(no output)"]
        log(f"save {name}: {out[0]}")
        if saved.returncode != 0:
            log(f"STOP after {name}: secrets check or save failed")
            sys.exit(4)
        if cost > 2 * ESTIMATE[model]:
            log(f"STOP after {name}: cost ${cost:.3f} > 2 x estimate ${ESTIMATE[model]:.2f}")
            sys.exit(5)
        if spent > args.batch_cap:
            log(f"STOP after {name}: batch total ${spent:.2f} > cap ${args.batch_cap:.2f}")
            sys.exit(6)
    log(f"batch done: total ${spent:.2f}")


if __name__ == "__main__":
    main()
