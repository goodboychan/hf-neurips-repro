"""Run the planned frontier-agent trials on the construction environment's published Harbor tasks.

    python3 -I rl_env/tools/run_agent_trials.py --tasks-dir DIR --jobs-dir DIR --batch-cap USD
                                                [--pilot] [--workers N] [--dry-run]

The plan is fixed in rl_env/README.md ("Frontier agents on the Harbor tasks") before the first trial:
MODELS x plan_tasks(), one trial each, `terminus-2` from Harbor 0.27.0, max_turns 100, the tasks' own time
limits, no re-runs. plan_tasks() is the selection rule: for each of the 8 settings (algorithm x
normalization x next features), the first two held-out variants in id order, then the paper's two tasks.
--tasks-dir holds the task folders as published on the Hub (dataset revision REVISION).

Each trial runs `harbor run -p TASKS_DIR/icrl-construct-<id> -a terminus-2 -m MODEL --ak max_turns=100 -n 1
-k 1 --max-retries 0 -q -o JOBS_DIR --job-name NAME`, with the API keys loaded from the key file inside that
command only (this script never reads the file). Then tools/save_job.py copies the job into
validation/jobs/NAME with local details scrubbed and the secrets check passed. A trial whose job is already
saved there is not run again.

--pilot runs only the first task, with every model. --models limits a run to some of the models. Up to --workers trials run at once, at most
--per-provider of them (default 1) for one provider. No new trial starts when the 5-minute load average is above 18 (it waits), and none at all after:
available memory below 20 GiB, a finished trial that cost more than twice its estimate, a failed save, or a
batch total (finished trials plus the estimates of running ones and of the next) that would pass
--batch-cap. Running trials are always let finish. Progress lines go to stdout and to
validation/agent_trials_run.log (no paths, no keys).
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

sys.dont_write_bytecode = True
RL_ENV = Path(__file__).resolve().parents[1]
JOBS_SAVED = RL_ENV / "validation" / "jobs"
RUN_LOG = RL_ENV / "validation" / "agent_trials_run.log"
KEYS_FILE = Path(os.environ.get("AGENT_KEYS_FILE", Path.home() / ".config" / "hf-neurips-repro" / "agent-keys.env"))
REVISION = "ec97a768"  # Hub dataset revision of the task folders
FLAGS = ["-a", "terminus-2", "--ak", "max_turns=100", "-n", "1", "-k", "1", "--max-retries", "0", "-q"]
MODELS = ["anthropic/claude-opus-5-5", "openai/gpt-6.2-astra", "subq/subq-savant-1.4",
          # Amendment 1 (2026-12-09, the user's request after the pilot): more models of each provider
          "anthropic/claude-sonnet-5-5", "anthropic/claude-haiku-5-5", "openai/gpt-6.2-sol", "openai/gpt-6-luna",
          "anthropic/claude-fable-5-2",
          # Amendment 1: the base and GRPO-trained Qwen3-4B, served locally by tools/local_agent_server.py
          "local/qwen3-4b-base", "local/qwen3-4b-trained"]
# How each model is called: LiteLLM's model name, the provider (for --per-provider), extra agent kwargs, and a shell
# snippet run before Harbor for that trial only. SubQ's API is OpenAI-compatible (https://docs.subq.ai/using-the-api/),
# so LiteLLM calls it as an OpenAI model at SubQ's base URL with the SubQ key in OPENAI_API_KEY; the local server
# needs no key, but LiteLLM wants one set.
LOCAL = ["--ak", "api_base=http://127.0.0.1:8765/v1"]
CALL = {
    "anthropic/claude-opus-5-5": ("anthropic/claude-opus-5-5", "anthropic", [], ""),
    "openai/gpt-6.2-astra": ("openai/gpt-6.2-astra", "openai", [], ""),
    "subq/subq-savant-1.4": ("openai/subq-savant-1.4", "subq", ["--ak", "api_base=https://api.subq.ai/v1"],
                             'export OPENAI_API_KEY="${SUBQ_API_KEY:?}"; '),
    "anthropic/claude-sonnet-5-5": ("anthropic/claude-sonnet-5-5", "anthropic", [], ""),
    "anthropic/claude-haiku-5-5": ("anthropic/claude-haiku-5-5", "anthropic", [], ""),
    "openai/gpt-6.2-sol": ("openai/gpt-6.2-sol", "openai", [], ""),
    "openai/gpt-6-luna": ("openai/gpt-6-luna", "openai", [], ""),
    "anthropic/claude-fable-5-2": ("anthropic/claude-fable-5-2", "anthropic", [], ""),
    "local/qwen3-4b-base": ("openai/qwen3-4b-base", "local", LOCAL, "export OPENAI_API_KEY=local-no-key; "),
    "local/qwen3-4b-trained": ("openai/qwen3-4b-trained", "local", LOCAL, "export OPENAI_API_KEY=local-no-key; "),
}
# Per-trial cost estimate (USD) for the 2x stop rule. Pilot (h001, 2026-12-09): Opus $0.068, GPT $0.069; the
# estimate is 3x that, rounded up to $0.20 (the pilot task's setting may be the easiest). Before the pilot they
# were $0.80 and $0.50. SubQ: no trial yet, and LiteLLM has no price for it, so Harbor reports no cost.
ESTIMATE = {
    "anthropic/claude-opus-5-5": 0.20,
    "openai/gpt-6.2-astra": 0.20,
    "subq/subq-savant-1.4": 0.50,
    # Amendment 1: each model's cost per trial on reproduction task 1.1 times the pilot's Opus ratio (0.068 / 0.22),
    # at least $0.10 as in the earlier trial plans: Sonnet ~0.05, Haiku ~0.003, sol ~0.02, luna ~0.002,
    # Fable ~0.44 (rounded up to 0.60: its empty all-thinking replies added turns before).
    "anthropic/claude-sonnet-5-5": 0.10,
    "anthropic/claude-haiku-5-5": 0.10,
    "openai/gpt-6.2-sol": 0.10,
    "openai/gpt-6-luna": 0.10,
    "anthropic/claude-fable-5-2": 0.60,
    "local/qwen3-4b-base": 0.0,  # local GPU, no API cost
    "local/qwen3-4b-trained": 0.0,
}


def plan_tasks():
    rows = [json.loads(line) for line in (RL_ENV / "variants" / "variants.jsonl").open()]
    held = sorted((r for r in rows if r["split"] == "heldout" and r["id"].startswith("h")), key=lambda r: r["id"])
    cells = {}
    for r in held:
        s = r["spec"]
        picked = cells.setdefault((s["algorithm"], s["normalization"], s["next_features"]), [])
        if len(picked) < 2:
            picked.append(r["id"])
    assert len(cells) == 8 and all(len(v) == 2 for v in cells.values())
    return sorted(i for ids in cells.values() for i in ids) + ["paper-sarsa", "paper-ac"]


def job_name(model, vid):
    return f"agent-{model.split('/', 1)[1]}-{vid}"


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
    trials = [p for p in job_dir.iterdir() if p.is_dir()] if job_dir.is_dir() else []
    if len(trials) != 1:
        return None
    path = trials[0] / "result.json"
    return json.loads(path.read_text()) if path.is_file() else None


def provider(model):
    return CALL[model][1]


def start(model, vid, args):
    name = job_name(model, vid)
    task = args.tasks_dir / f"icrl-construct-{vid}"
    litellm_name, _, extra, pre = CALL[model]
    harbor = " ".join(shlex.quote(x) for x in
                      ["harbor", "run", "-p", str(task), "-m", litellm_name, *FLAGS, *extra,
                       "-o", str(args.jobs_dir), "--job-name", name])
    console = args.jobs_dir / f"{name}.console.log"
    cmd = (f"set -a; . {shlex.quote(str(KEYS_FILE))}; set +a; {pre}"
           f"exec {harbor} > {shlex.quote(str(console))} 2>&1")
    return subprocess.Popen(["bash", "-c", cmd], cwd=args.jobs_dir)


def finish(model, vid, rc):
    """Read the trial's result and save the job. Returns (cost, stop reason or None)."""
    name = job_name(model, vid)
    job_dir = ARGS.jobs_dir / name
    r = trial_result(job_dir)
    if r is None:
        log(f"STOP after {name}: harbor exit {rc}, no trial result")
        return 0.0, "no result"
    rewards = (r.get("verifier_result") or {}).get("rewards") or {}
    cost = (r.get("agent_result") or {}).get("cost_usd") or 0.0
    exc = (r.get("exception_info") or {}).get("exception_type")
    log(f"done {name}: reward {rewards.get('reward')}, cost ${cost:.3f}, exception {exc}, harbor exit {rc}")
    saved = subprocess.run([sys.executable, "-I", str(RL_ENV / "tools" / "save_job.py"), str(job_dir), name],
                           capture_output=True, text=True)
    out = (saved.stdout.strip() or saved.stderr.strip()).splitlines() or ["(no output)"]
    log(f"save {name}: {out[0]}")
    if saved.returncode != 0:
        return cost, "secrets check or save failed"
    if cost > 2 * ESTIMATE[model]:
        return cost, f"cost ${cost:.3f} > 2 x estimate ${ESTIMATE[model]:.2f}"
    return cost, None


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-dir", type=Path, required=True)
    ap.add_argument("--jobs-dir", type=Path, required=True)
    ap.add_argument("--batch-cap", type=float, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--models", nargs="*", default=MODELS, choices=MODELS)
    ap.add_argument("--per-provider", type=int, default=1)
    ARGS = args = ap.parse_args()
    args.tasks_dir, args.jobs_dir = args.tasks_dir.resolve(), args.jobs_dir.resolve()
    args.jobs_dir.mkdir(parents=True, exist_ok=True)
    tasks = plan_tasks()[:1] if args.pilot else plan_tasks()
    missing = [v for v in tasks if not (args.tasks_dir / f"icrl-construct-{v}" / "task.toml").is_file()]
    if missing:
        sys.exit(f"task folders missing: {missing}")
    pending = [(m, v) for v in tasks for m in MODELS if m in args.models and not (JOBS_SAVED / job_name(m, v)).exists()]
    log(f"batch start ({'pilot' if args.pilot else 'plan'}, tasks rev {REVISION}): {len(pending)} trials, "
        f"{args.workers} at once, cap ${args.batch_cap:.2f}, estimates "
        + ", ".join(f"{m.split('/')[1]} ${e:.2f}" for m, e in ESTIMATE.items())
        + (" (dry run)" if args.dry_run else ""))
    if args.dry_run:
        for m, v in pending:
            print(" ", job_name(m, v))
        return
    running, spent, stop = {}, 0.0, None
    while running or (pending and not stop):
        for name in list(running):
            model, vid, proc = running[name]
            if proc.poll() is None:
                continue
            del running[name]
            cost, reason = finish(model, vid, proc.returncode)
            spent += cost
            log(f"batch total ${spent:.2f} after {name}")
            if reason and not stop:
                stop = reason
                log(f"STOP (no new trials): {reason}")
        if pending and not stop and len(running) < args.workers:
            busy = [provider(m) for m, _, _ in running.values()]
            nxt = next(((m, v) for m, v in pending if busy.count(provider(m)) < args.per_provider), None)
            if nxt is not None:
                model, vid = nxt
                committed = spent + sum(ESTIMATE[m] for m, _, _ in running.values()) + ESTIMATE[model]
                if avail_gib() < 20:
                    stop = f"available memory {avail_gib():.0f} GiB < 20"
                    log(f"STOP (no new trials): {stop}")
                elif committed > args.batch_cap:
                    stop = f"batch total with estimates ${committed:.2f} would pass the cap ${args.batch_cap:.2f}"
                    log(f"STOP (no new trials): {stop}")
                elif load5() > 18:
                    log(f"waiting: 5-min load {load5():.1f} > 18")
                    time.sleep(60)
                else:
                    pending.remove(nxt)
                    name = job_name(model, vid)
                    log(f"start {name} (load5 {load5():.1f}, available {avail_gib():.0f} GiB)")
                    running[name] = (model, vid, start(model, vid, args))
                    continue
        time.sleep(10)
    log(f"batch end: total ${spent:.2f}, {len(pending)} planned trials not run" + (f" (stopped: {stop})" if stop else ""))


if __name__ == "__main__":
    main()
