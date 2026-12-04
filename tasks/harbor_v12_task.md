# Task: Harbor task v1.2 for 2605.05755, one that separates current models

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`,
`papers/2605.05755-icrl-transformer-theory/README.md`, `papers/2605.05755-icrl-transformer-theory/harbor/README.md`,
`harbor/validation/agent_trials.md`, `harbor/validation/discrimination.md`, `tasks/harbor_agent_trials_task.md` and the
task folder `harbor/tasks/icrl-table1-seed3/` before doing anything. Write every message, file and commit in English:
the session trace is published as it is.

## Why

The Harbor task is entered as an open artifact (not in the RL environment category, which also asks for a model
post-trained on the environment; do not claim that category). Version 1.1 checks faithful execution well (oracle 1.0
on x86 and arm64, every other seed and the printed table 0), but in 21 agent trials every trial that reached the task
scored 1.0, so it does not separate current models. Most agents finished in about 5 minutes. The instruction spells
out most of the places where a run can go wrong (which blocks, float64, signed values, the sign symmetry,
single-threaded defaults, run time), so the task mostly tests following a recipe.

Version 1.2 should test what a reproduction actually needs: finding the protocol in the paper and the code, and
producing a pipeline that gives the right numbers for a run nobody has published. It must stay fair: every
requirement follows from the paper, the code and the instruction, and an expert who follows them scores 1.0.

## Rules

- **Version 1.1 stays as it is**, with its 21 trials, in the dataset and the README. Version 1.2 is a new task folder
  (and a new `registry.json` version); do not edit `tasks/icrl-table1-seed3/`.
- **Fix the design before any agent trial**, and do not tune the task to trial results. Before the design is frozen,
  test it only with the oracle, `nop` and wrong baselines. If an agent trial later shows a real problem with the task
  (an ambiguity, a leak, an unfair check), report it with the evidence and ask; a fix is a new version, and the trials
  on 1.2 stay recorded. If 1.2 still gives every model 1.0, report that plainly.
- Keys and money as in `tasks/harbor_agent_trials_task.md` (*Keys and money*): load the key file only inside the
  command that starts Harbor, never print, log or commit a key or any balance, and **ask the user before every batch
  of trials** with the measured or estimated cost. Stop and ask if a trial costs more than twice the estimate.
- Three trials in v1.1 ended with HTTP 403 `model_access_suspended`. Before each batch, run
  `harbor/tools/route_check.py` (one cheap call per model) and report any model that is refused; do not retry a
  refused model in a loop.
- Local Docker only (linux/arm64). The FB session (`papers/2603.20103-fb-spectral-alignment/`) has priority until
  its last runs end (about 00:30 on 5 December, KST): until then run one heavy job at a time, check `uptime` and
  `free -g` between jobs, wait if the 5-minute load average is above 18, and stop if available memory drops below
  20 GiB. Do not touch its files or units. Long batches go in their own unit
  (`systemd-run --user --unit=harbor-v12-<name> --same-dir --collect ...`).
- **x86 check:** the oracle must also score 1.0 on x86 for every reference the design uses. If that needs Modal, do a
  local timing run first, write the cost estimate in the Harbor README and ask the user (CLAUDE.md). New reference
  runs (for example new seeds) must be produced on x86 and arm64 and agree within the tolerances.
- Secrets check (`harbor/tools/save_job.py`, `secrets_check.py`) on every saved job before anything is committed or
  uploaded; commit its output.
- Edit only `papers/2605.05755-icrl-transformer-theory/harbor/` and, for one line on the results, the 2605.05755 README
  and `hub/index.html` (keep the shared-ui style block, `<base target="_blank">` and the repro-nav footer). The
  coordinator edits the top `README.md`. Do not touch the workflow app (another session is changing it) or other
  papers. Stage only your own paths (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** each batch of trials, any Modal spending, each upload to the Hub dataset
  `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755` or the 2605.05755 Space, and before pushing to
  GitHub; list every commit a push would send, as its own step before pushing.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **Read the v1.1 trajectories** (a few per model) and list where the agents spent effort and what the instruction
   gave away. Use this only to choose what to stop giving away, not to aim at any one model's weakness.
2. **Design** and show the user before building. Candidate levers (pick and combine; say what each costs in run time
   and what could make it unfair):
   - **An instruction without the recipe:** keep the goal, the exact definitions of the reported quantities and the
     output schema; drop the operational tips (which function compares the blocks, precision, sign hints, threading,
     run times). Every dropped tip must still be recoverable from the paper text in the container (add the paper's
     relevant pages or appendix as text if the agent cannot read it otherwise) or from the code.
   - **A hidden seed:** the agent delivers a script (for example `/app/reproduce.py --seed N --out FILE`), and the
     verifier runs it on a seed the instruction does not name and compares with a reference for that seed. This tests
     a reusable pipeline and removes any chance of copying public numbers. It needs a verifier image with the
     environment's packages and author code, a longer verifier timeout, and **it runs agent code next to the
     reference**: the agent's script must not be able to read the reference, the hidden seed or the tests (for
     example run it as an unprivileged user with `/tests` unreadable, or keep the hidden values out of the image the
     script runs in). Add a "cheater" baseline that tries to read them; it must score 0.
   - **Something the authors' code does not print directly:** for example a budget K that the default run does not
     save, or a second configuration from the paper. Only if the paper defines it and the reference is checked on
     both architectures.
   - **The time limit:** only if a realistic budget (with margin for a slow cloud vCPU) still holds; do not make the
     task a speed test.
   Write down, for the chosen design, the expected failure points and what score each wrong baseline should get.
3. **Build and validate** (after the user agrees to the design): the new task folder, reference(s) with provenance,
   oracle 1.0 on arm64 and x86, `nop` 0, the v1.1 baselines plus new ones (recipe mistakes such as |cos|, float32,
   the wrong blocks, the public seed-3 numbers, and the cheater if the verifier runs agent code). Update
   `discrimination.md` (or add a 1.2 section) with the margins. `harbor lint` passes. Ask an independent reviewer (a
   subagent given only the new `instruction.md`, the paper text and the code) to list anything ambiguous, and resolve
   each point before trials.
4. **Trial plan** written into the Harbor README and committed before the first batch: `terminus-2` with the same
   seven models as v1.1, 3 trials each, same settings unless the design needs a change (say which). Estimate the cost
   from v1.1 (about $4 for 21 trials) and the new run time, and ask.
5. **Trials and analysis** in `agent_trials.md` (a 1.2 section next to 1.1): per-trial table, per-model summary, where
   each failed trial went wrong (with trajectory links), and what the results say about the task. Short *Agent trials*
   update in the Harbor README, one line in the 2605.05755 README and `hub/index.html`.
6. **Publish (after asking):** the Hub dataset (v1.2 alongside 1.1, `registry.json` with both versions, the card
   updated by `tools/stage_hub.py`), the 2605.05755 Space if its text changes, and the GitHub push.

## Timing

The submission deadline is 13 December (AoE). Aim to show the design by 5 December, finish the trials by
8 December and publish by 9 December. If the design cannot be validated by 7 December, stop and report; v1.1 stays
the entry.

## Report

The design and what it stops giving away, the validation table (oracle on both architectures, nop, every baseline,
the cheater if any), the reviewer's points and how each was resolved, the trial plan as run, the per-trial table, the
per-model summary, the failure analysis, the total cost per provider, the secrets-check output, commits, every upload
(repo, commit id), and anything left out with the reason.
