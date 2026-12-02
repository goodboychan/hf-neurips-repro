# Task: a Harbor task from the 2605.05755 reproduction (Best RL environment)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, this folder's `README.md`, `run_all.py`,
`results/ours.json` and this file before doing anything. Write every message, file and commit in English:
the session trace is published as it is.

## Why

The award category reads: "Best RL environment: build an RL environment from a paper that lets AI agents
practise reproducing its results, or be evaluated on it. Format: Harbor or OpenEnv." The Table 1
reproduction of 2605.05755 is a good basis for one:

- it is verified;
- it is CPU-only and deterministic;
- our per-seed results are committed (`results/ours.json`), so a checker can compare numbers.

A research pass compared the two formats.

- **Harbor** (harbor-framework/harbor, version 0.27, task schema "1.4") fits one long, file-based task with a
  numeric checker.
- **OpenEnv** is built for short reset/step loops, with a 60 s default message timeout. It can run Harbor tasks
  as they are (`openenv[harbor]`), so one Harbor task covers both.

Read the current docs before writing anything: https://docs.harborframework.com/llms.txt, in particular the
pages `tasks/overview`, `tasks/configuration`, `tasks/environment`, `tasks/verifier`, `tasks/artifacts`,
`tasks/lint`, `jobs/run-a-job` and `datasets/git-repos`. Follow the configuration reference, not the older
tutorial, which still shows `version = "1.0"`. A close example is the ReplicationBench adapter in the Harbor repo.

## Rules

- **Do not change** the reproduction's results, verdict or files. All new files go in `harbor/` inside this
  folder.
- **CPU only.** Another job uses the GPU and 10 CPU cores, so limit Docker runs to 8 CPUs. Follow the memory rules
  in `CLAUDE.md`.
- **Local Docker is arm64 only** (no x86 emulation). The image must build on both arm64 and x86. Test locally
  on arm64, and run the x86 check on a remote sandbox (Modal, or Harbor's Hugging Face sandbox if it works).
- **Ask the user before:**
  - any paid compute (give an estimate first);
  - using a model API key for an agent trial;
  - creating a Hub dataset;
  - editing the Space;
  - logging in to the Harbor registry;
  - pushing to GitHub.
- Commit as you go.
- Do not publish this session's trace and do not build tools to export or rewrite it.

## Design (a suggestion; adapt it after reading the author code)

1. **Task.** The agent reproduces Table 1 (Appendix K.2) for **seed 3**:
   - train SARSA and actor-critic at K ∈ {100, 500, 1000, 5000};
   - for each, report the unrounded Frobenius cosine and the least-squares scale factor of the two effective
     blocks against the closed-form constructions;
   - write `/app/results.json` with a schema you define in `instruction.md`.

   The authors' saved runs and the paper only cover seed 2, so seed 3 numbers cannot be copied from the code
   or the paper. Do not include the closed-loop returns unless they are cheap.
2. **Environment.**
   - Base image: a pinned `python:3.12-slim`, multi-arch.
   - Pinned CPU wheels: torch 2.8.0 from the CPU index, plus numpy, scipy and matplotlib as in `env/requirements.txt`.
   - Author code cloned at the pinned commit into `/app/code` during the build.
   - The agent runs with `network_mode = "no-network"`. Our results are public on GitHub and the Hub, and the
     agent must not be able to fetch them.
   - The reference values and the tests must not be in the image (`harbor lint` checks this).
   - Resources: `cpus = 8`, `memory_mb = 16384`, agent `timeout_sec` about 7200, verifier about 300.
3. **Verifier** (`tests/test.sh` plus a Python checker).
   - Compare each cell of `/app/results.json` with the seed-3 reference taken from `results/ours.json`, and
     record where the reference came from.
   - Write `/logs/verifier/reward.json` with `"reward"` = the fraction of cells within tolerance, plus one key
     per group.
   - A missing or malformed file writes reward 0. It must not leave the reward unset.
   - **Sign symmetry.** For some seeds the learned blocks flip sign together, which is a symmetry of the model
     (see the README). Decide whether the checker accepts a joint sign flip of both blocks, and explain the
     choice in the task README.
   - **Tolerance.** It must be:
     - well above the difference between machines: compare the oracle on arm64 and on x86 with the reference;
     - below the seed-to-seed spread of each cell, so that other seeds' numbers, or the authors' seed-2
       numbers, score low.

     Show this in a table: the reward that each of seeds 0, 1, 2 and 4 from `results/ours.json`, and the
     authors' saved seed-2 run, would get. Cells where seeds cannot be told apart, such as cos at K = 5000,
     either get less weight or are named in the README as free points.
4. **Oracle.** `solution/solve.sh` runs the real pipeline at seed 3 and writes the JSON. It must score 1.0:
   - locally on arm64 Docker;
   - once on x86 (remote sandbox, after asking).

   Also check that the `nop` agent scores 0 and that `harbor lint` passes. Record the wall times.
5. **Optional, only with the user's OK.** One real agent trial (for example `claude-code` with a small model,
   or an open model through an API), to show the task can be solved and how long it takes. Record the reward
   and cost.
6. **Docs and publishing.**
   - **README** in `harbor/`: what the task tests, how to run it (exact `harbor` commands), the scoring and
     tolerance table, where the reference came from, measured times, and the limits.
   - **Hub dataset.** After asking, publish the task as a public Hub dataset with `tasks/` and `registry.json`.
     Use the hackathon org and the organisers' naming, for example
     `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755`. Read the organisers' examples first
     (`neurips26-rl-env-flashkmeans-2603.09229` and `neurips26-rl-env-faq-2601.20251`, with their `-outputs`
     datasets and the `neurips26-rl-env-flashkmeans-rl-trackio` Space) and follow their layout where it fits. Then check that
     `harbor run --repo https://huggingface.co/datasets/... -p ...` works from a clean folder (exact syntax
     per the docs).
   - **Harbor Hub** (`harbor publish`) only if the user wants it.
   - **Links.** Link the task from this paper's README and from its Space (`Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755`).
     Add a section and keep the existing content.
