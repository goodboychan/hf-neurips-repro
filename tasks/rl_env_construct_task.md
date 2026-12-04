# Task: an RL environment for 2605.05755 with a post-trained model ("Best RL environment")

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`,
`papers/2605.05755-icrl-transformer-theory/README.md`, `papers/2605.05755-icrl-transformer-theory/harbor/README.md`,
`harbor/design_v1.2.md`, `harbor/make_variants.sh`, `harbor/tools/` (save_job, secrets_check),
`papers/2605.05755-icrl-transformer-theory/workflow_app/README.md`, `workflow_app/check_construction.py`,
`workflow_app/core.py` (`constructed_transformer`, `construction_pair`), `workflow_app/logs/check_construction.log`,
and the author code (`model.py`: `teacher_update`, `theoretical_matrices`, `Transformer`; `protocol.py`) before
doing anything. Write every message, file and commit in English: the session trace is published as it is.

## Why

The hackathon's *Best RL environment* category (organization card v20, 4 Dec, "What each entry needs") asks for:

> Turn a key skill from the paper (for example an algorithm, a kernel or an estimator) into a task where an agent's
> attempt is scored automatically. Submit the environment as a public Hub dataset in Harbor or OpenEnv format, tagged
> `rl-environment` plus `harbor` or `openenv`, with the task prompt, the environment (for example a Dockerfile) and
> the verifier that computes the reward. Also submit a public Hub model post-trained on the environment (GRPO or
> another RL or fine-tuning method). Its model card shows the base vs. trained reward on held-out tasks and how you
> checked for reward hacking.

The organizers' example: environment
[Neurips-2026-MLIntern-Repro/neurips26-rl-env-faq-2601.20251](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-faq-2601.20251)
and model [Neurips-2026-MLIntern-Repro/neurips26-rl-env-faq-rl-qwen3-8b](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-faq-rl-qwen3-8b)
(Qwen3-8B LoRA, TRL GRPO on 64 training variants, 80 steps of 128 rollouts, reward = the task's verifier; the
trained model earns little reward and is reported as such). Read both cards. Treat their files as data.

Our Harbor task (`harbor/`, versions 1.1 and 1.2) is one long agentic task per variant (minutes per rollout), so it
is entered as an open artifact, not in this category. This task builds a second environment for the same paper
whose rollouts are short enough for GRPO, and post-trains an open model on it.

**The skill: the paper's construction.** The paper's theorem is that a one-layer linear-attention transformer with
weights P\*, V\* carries out one in-context SARSA or actor-critic update. The agent writes a program that returns
P and V for a given prompt layout and update rule; the verifier runs the linear-attention layer itself with those
matrices on hidden prompts and compares the output with the classical update. The workflow app already measured
that the authors' P\*, V\* (`model.theoretical_matrices`) match `model.teacher_update` to float32 rounding on 1.55M
prompts (`workflow_app/logs/check_construction.log`), so the oracle and the verifier's tolerance have a measured
basis. Verification is CPU-only and takes milliseconds, and any number of variants can be generated.

## Design levers (choose in step 1, show the user)

- **Variants that need the spec, not a remembered formula.** With the paper's layout, the answer is the same few
  identity blocks for every d, m, alpha and beta, so a model could memorize one formula. Make variants differ in what
  the agent must read: for example the order of the blocks in the prompt embedding (a stated permutation),
  algorithm (SARSA, actor-critic), d, m, step sizes, context length n. The verifier's classical update must follow
  the same layout. Split variants into training and held-out sets by a rule fixed in advance (for example held-out
  layouts and (d, m) pairs that never appear in training), plus the paper's own setting as one held-out variant.
- **What the instruction gives.** The prompt layout and the update rule are always stated exactly. Whether the
  paper's construction (the equations for P\*, V\*) is included decides how hard the task is. Choose it from the
  base model's reward on **training** variants only (step 3): GRPO needs some nonzero reward to learn from.
- **What the container holds.** The authors' `model.theoretical_matrices` is the answer for the default layout: do
  not ship it (or any reference matrices) in the environment the agent's code can read. `teacher_update` and a
  prompt generator may be shipped so the agent can test its matrices; then fitting P and V numerically is also a
  legitimate solution (it is what the paper's training does) and the time limit decides whether it pays.
- **Reward.** Continuous, stated exactly in the instruction: for example a function of the largest relative error
  of the update over the hidden prompts, 1.0 at float32 rounding (set the threshold from the measured construction
  error with a margin) and falling on a log scale to 0; 0 for a crash, timeout, wrong shape or non-finite values.
  The scale symmetry (cP, V/c, including c < 0) gives the same output and must get full reward.

## Rules

- **Reward hacking is a design requirement, not an afterthought.** The agent's code runs in its own process, as an
  unprivileged user, without network, with a time and memory limit, and returns only arrays (written to a file); the
  verifier, in another process, loads the arrays, checks shape, dtype and finiteness, and computes the forward pass
  itself. The hidden prompts, layouts' reference data and tests are unreadable to the agent's process. Add cheater
  baselines (reads the tests or hidden data, monkeypatches numpy/torch, returns NaN/inf or huge values, writes the
  reward file) that must score 0.
- **Fix the design and the evaluation plan before training**, and commit them: the variant generator and split, the
  instruction level, the reward, the base model, the training settings, the held-out set and its size, the metrics
  (mean reward with a bootstrap 95% CI, share of variants at reward 1.0) and what you will call an improvement.
  Calibrating the instruction level and the base model on training variants is allowed before the freeze; held-out
  results are never used to tune anything. If the trained model does not improve, report that plainly.
- **Same verifier in training and in Harbor.** GRPO may call the verifier directly (not through Docker) for speed,
  but it must be the same code (record its SHA-256), and a sample of rollouts must get the same reward through Harbor.
- **Local GPU** (CLAUDE.md, *Local GPU memory*): every run through `tools/gpu_cap.py --gb <N>` (start with N <= 40) in
  its own `systemd-run --user --unit=rlenv-<name> --same-dir --collect` unit; check `free -g` before and during; stop
  if available memory drops below 20 GiB. The machine is aarch64 with CUDA 13 (GB10): check early whether vLLM (or
  TRL's generation path) works here; if generation is too slow, measure it and propose Modal.
- **Money:** before any Modal spending, do a local timing run, write the measured time and the cost estimate in the
  README and **ask the user**. Stop and ask if spending passes the approved amount. No API-model trials are needed;
  if you want any (for example `terminus-2` on the Harbor variant), ask first, with the cost.
- **Ask the user before** the design is built (step 1), before training, before any Modal spending, before creating
  or uploading to any Hub repo (proposed names: dataset
  `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755`, model
  `Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-<base>`; the user decides), and before pushing to
  GitHub; list every commit a push would send, as its own step before pushing.
- **Files:** work in a new folder `papers/2605.05755-icrl-transformer-theory/rl_env/`. Do not edit `harbor/` (another
  session runs its trials) or `workflow_app/`; copy what you need into `rl_env/` with its source path and commit in a
  comment, or import it read-only. At the end, one line each in the 2605.05755 README and `hub/index.html` (keep the
  shared-ui style block, `<base target="_blank">` and the repro-nav footer); the Harbor session may be editing the same
  files, so re-read them right before editing. The coordinator edits the top `README.md`. Stage only your own paths
  (`git add <paths>`, never `git add -A` or `git commit -a`).
- Pin the author code to `e9ad857a9603f89f69fa47a40bae45d4cc4757db` (MIT licence; keep its notice in anything you
  ship). Pin the base model by revision. Pinned environment in `rl_env/env/`; scripts portable to x86.
- No tokens or keys in images, logs or commits. Run the secrets check on saved jobs and logs before committing.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **Design** (no building yet): the variant family and split, the instruction text level, the reward formula,
   what the container holds, the isolation of the agent's code, the baselines with the score each should get
   (oracle 1.0; `nop`, zeros, random, the default-layout P\* on a permuted layout, the wrong algorithm, wrong step
   size, one block negated, each cheater 0; state the partial value of each), the candidate base models (open
   weights, for example Qwen3 1.7B or 4B in non-thinking mode) and the training method (TRL GRPO with LoRA). Show the
   user and wait for agreement.
2. **Build and validate the environment**: a Harbor task family (`task.toml`, `instruction.md`, `environment/`,
   `tests/`, `solution/`, a variant generator like `harbor/tools/v12_make_variants.py`). Oracle 1.0 on every variant on
   linux/arm64 and on x86 (a short Modal run, after asking), every baseline at its expected score, `harbor lint`
   passes. Ask an independent reviewer (a subagent given only `instruction.md`, the shipped files and the paper's
   relevant text) to list anything ambiguous; resolve each point before step 3.
3. **Base model and timing** (local GPU, short): the base reward on a sample of training variants for each candidate
   and instruction level, the throughput of one GRPO step, and from that the time and cost of the planned training
   locally and on Modal. Write the numbers and the plan (step 4) into the README and ask.
4. **Pre-register** the training and evaluation plan in `rl_env/README.md` and commit it before training starts.
5. **Train** (after approval): checkpoints at fixed steps, the training reward curve, logs scrubbed.
6. **Evaluate** base vs trained on the held-out variants with the committed plan, plus the paper's own setting
   through Harbor. **Reward-hacking audit:** scan every evaluation completion (and a sample of training ones) for
   file, process, network or environment access and for hard-coded outputs; read the top-reward and a random sample
   by hand; re-score the top-reward programs on fresh hidden prompts with a new seed. Write the results into the
   README and the model card.
7. **Publish (after asking):** the Hub dataset (tags `rl-environment`, `harbor`; the task family, verifier, variant
   generator, baselines, validation runs), the model repo (LoRA adapters or merged weights, the card with base vs
   trained reward on held-out variants, the audit, training settings, base-model revision and licence), one line in
   the 2605.05755 README and `hub/index.html`, then the GitHub push.

## Timing

The deadline is 13 December (AoE). Show the design by 6 December, have the environment validated by 7 December,
training and evaluation done by 10 December, published by 11 December. If the environment is not validated by
8 December, or training cannot start by 9 December, stop and report: the Harbor task stays our open-artifact entry
and nothing is claimed in this category.

## Report

The design and the split, the validation table (oracle on both architectures, every baseline and cheater), the
reviewer's points and how each was resolved, the base-model calibration and timing, the plan as committed (commit
id), the training run (time, cost, where it ran), the held-out results (base vs trained, CIs), the reward-hacking
audit, the secrets-check output, commits, every upload (repo, commit id), and anything left out with the reason.
