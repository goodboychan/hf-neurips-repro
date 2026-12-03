# Task: real-agent trials on the 2605.05755 Harbor task

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`,
`papers/2605.05755-icrl-transformer-theory/harbor/README.md` and the task folder
`papers/2605.05755-icrl-transformer-theory/harbor/tasks/icrl-table1-seed3/` before doing anything. Write every message,
file and commit in English: the session trace is published as it is.

## Why

The task is our *Best RL environment* entry. It is validated with the oracle (1.0 on x86 and arm64), `nop` (0.0) and
four wrong baselines (all 0.0), but the README says "No real agent trial was run". A judge's first question about an
environment is how real agents do on it. A small, fixed set of trials with current models shows whether the task
separates agents, where they fail (seed, budgets, blocks, sign, precision, time) and what a trial costs.

## Keys and money

- The user puts the API keys in `~/.config/hf-neurips-repro/agent-keys.env` (mode 600, outside the repo), as
  `ANTHROPIC_API_KEY=...` and `OPENAI_API_KEY=...`. Load the file only inside the command that starts Harbor (for
  example `bash -c 'set -a; . <file>; set +a; exec harbor run ...'`). **Never print, echo, log or commit a key**, never
  export it in your own shell, and check presence by name only (`test -n "$ANTHROPIC_API_KEY" && echo set`).
- The Anthropic key belongs to a Console organization that holds the Max plan's monthly API credits and no card, so
  spending stops at that balance. OpenAI is paid from the user's own balance. Do not write any balance into a file,
  log, commit or message that is published.
- **Ask the user before every batch of trials** with the measured or estimated cost. Stop and ask if a trial costs more
  than twice the estimate or the batch total passes the approved amount.

## Rules

- **Evaluate the published task as it is** (dataset version 1.0, `tasks/icrl-table1-seed3`). Do not change its
  instruction, Dockerfiles, tests, reference, tolerances or timeouts because of what an agent did. If a trial shows a
  real problem with the task (an ambiguity, a leak, an unfair check), report it with the evidence and ask; a fix would
  be a new version, and the trials on 1.0 stay recorded.
- **Fix the trial plan before running it** and report every trial, including errors, timeouts and agent crashes. No
  re-runs to replace a bad result. Write the plan (agents, models, number of trials, settings) into the Harbor README
  before the first batch and commit it.
- Run on local Docker (linux/arm64; the oracle scores 1.0 here, see the *Limits* table for seed 3). Long batches go
  in their own unit: `systemd-run --user --unit=harbor-trials-<name> --same-dir --collect ...`. The FB session
  (`papers/2603.20103-fb-spectral-alignment/`) has priority: its runs hold about 13 of the 20 CPU cores until about
  midnight between 4 and 5 December (KST). Until it ends, run **one trial at a time** (each trial may use up to 8 CPUs
  and 16 GiB), check `uptime` and `free -g` between trials, wait if the 5-minute load average is above 18, and stop if
  available memory drops below 20 GiB. Do not touch its files or units. No Modal.
- Agents that run inside the container need `--allow-agent-host <api host>`. If an installed agent cannot install or
  start under the task's network policy, say so and use `terminus-2` (which runs on the host) for that provider
  rather than loosening the task.
- If Harbor or the agent offers a per-trial turn or spend cap, set it (about $10 per trial) and record it. Record the
  agent and model versions, Harbor version and every flag.
- **Secrets check before anything is committed or uploaded.** Job outputs can hold environment dumps, agent
  configs and trajectories. Extend `harbor/tools/save_job.py` (or add a check next to it) so that it fails if a saved
  file contains the literal value of either key (read the values from the key file, compare in memory, print only file
  names and counts), any `sk-` / `sk-ant-` token, a home-directory path, the host name or the user name. Run it on
  every job you save and commit its output.
- Files: `harbor/validation/jobs/<job>/` (scrubbed job outputs, trajectories included), `harbor/validation/agent_trials.md`
  (tables and failure analysis), a small script that builds the tables from the saved jobs, and the Harbor README.
  Stage only your own paths (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** each batch, before uploading to the Hub dataset
  `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755` or the 2605.05755 Space, and before pushing to GitHub.
  Do not edit the top `README.md` (the coordinator does) or other papers.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **Setup (no spending).** Harbor 0.27.0 is installed as a uv tool. Check `docker buildx`, that both keys are set
   (by name), and how Harbor names models and attempts for `claude-code`, `codex` and `terminus-2` (read its source and
   `harbor run --help`). List the OpenAI models the key can use (`GET /v1/models`, no cost) and ask the user which one
   to run with `codex`. Find where Harbor records tokens and cost per trial.
2. **Pilot: one trial**, `claude-code` with `claude-sonnet-5-5`. Report reward and sub-scores, agent time, input /
   cached / output tokens, cost, and whether the Max API credits paid for it (the user checks the Console billing
   page; Harbor runs Claude Code as `claude --print`, which the credit terms cover, but confirm). If the call is
   refused with "Credit balance too low", nothing is charged: report it and propose `terminus-2` with
   `anthropic/claude-sonnet-5-5`. From the pilot, estimate the cost of the full plan and ask.
3. **Planned trials (after approval).** Proposed: `claude-code` with `claude-opus-5-5`, `claude-sonnet-5-5` and
   `claude-haiku-5-5`, and `codex` with the OpenAI model the user picks, **3 trials each** (the pilot counts as the
   first Sonnet trial if its settings match). Optional, if the user wants it: `terminus-2` with one model, to separate
   the model from the harness.
4. **Analysis** in `agent_trials.md` and a short *Agent trials* section in the Harbor README (replace "No real agent
   trial was run"):
   - per trial: reward, `sarsa_cos` / `sarsa_scale` / `ac_cos` / `ac_scale`, valid file, agent time, tokens, cost;
   - per agent and model: mean reward and the spread over 3 trials (say plainly that 3 trials give a rough picture);
   - where each failed trial went wrong, read from its trajectory and `details.json` (wrong seed, wrong budgets,
     float32 vs float64, |cos| instead of signed values, scale factor definition, time limit, invalid JSON), with a
     link to the trajectory file;
   - what this says about the task's difficulty, including that the reference is public (the container has no
     network; note the models' training cutoffs against the date the reference was published).
   Add the cost to the README *Cost* section. Add one line on the results to the 2605.05755 README *Harbor RL
   environment* section and to `hub/index.html` (keep the shared-ui style block, `<base target="_blank">` and the
   repro-nav footer).
5. **Publish (after asking):** the Hub dataset (Harbor folder with the new `validation/` files), the 2605.05755 Space,
   and the GitHub push.

## Report

The plan as run, the per-trial table, the per-model summary, failure analysis, the total cost per provider, the
secrets-check output, commits, every upload (repo, commit id), and anything left out with the reason.
