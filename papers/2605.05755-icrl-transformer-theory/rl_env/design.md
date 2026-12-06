# RL environment for 2605.05755: build the paper's construction (design)

**Decision (user, 2026-12-05):** build as proposed, with the actor-critic reward scored per block and averaged
(section 3) and the spec file passed to the program at run time (section 1). This file was shown to the user and
committed before any part of the environment was built and before any model was run; later changes are listed at
its end. Task: `tasks/rl_env_construct_task.md`.

The Harbor task in `../harbor/` (versions 1.1 and 1.2) is one long agentic run per variant, too slow for GRPO. This
environment turns the paper's central object into short tasks that a verifier scores in milliseconds on a CPU. The
paper's theorem says a one-layer linear-attention transformer with weights P\*, V\* carries out one in-context SARSA
or actor-critic update. The agent writes a program that returns P and V for a stated prompt layout and update rule.
The verifier runs the attention layer itself on hidden prompts and compares the output with the classical update.

## 1. The task the agent sees

**The transformer** (the authors' `model.Transformer.forward` with `activation="linear"`, one head, as in the paper):
for a prompt H with D rows and n + 1 columns (n transitions, then one query column),

    out = H + (1/n) · V H (Hᵀ P H)

and the prediction is the query column of `out` at the rows of the parameter blocks.

**The layout** is a list of named row blocks in a stated order with stated row ranges (0-based). Context columns
j = 0..n-1 hold the data blocks; the query column holds the parameter blocks; every other entry is 0.

| block | rows | in | content |
|---|---|---|---|
| `x` | d | context | SARSA: φ(s_j, a_j); actor-critic: x(s_j) |
| `xn` | d | context | the same features at the next step, either already multiplied by γ ("discounted") or not ("raw") |
| `r` | 1 | context | reward r_j |
| `g` | m | context | actor-critic only: the actor's score vector g_j |
| `aux` | 1-3 | context | optional; other per-transition values, not used by the update |
| `one` | 1 | query | the constant 1 |
| `lam` | m | query | actor-critic only: actor parameter λ |
| `w` | d | query | critic parameter w |

**The update rule**, stated exactly in every instruction, with δ_j = r_j + γ̃ w·xn_j − w·x_j (γ̃ = γ for "raw",
1 for "discounted") and c = 1/n ("mean", the paper's) or 1 ("sum"):

- SARSA: w' = w + α c Σ_j δ_j x_j
- actor-critic: λ' = λ + α c Σ_j δ_j g_j and w' = w + β c Σ_j δ_j x_j

**What to deliver:** one Python file, run as `python3 solution.py SPEC_JSON OUT_NPZ`, that writes OUT_NPZ with
arrays `P` and `V` (each D × D, float32 or float64). SPEC_JSON is the variant's spec, shown verbatim in the
instruction (layout with row ranges, algorithm, d, m, n, α, β, γ, discounting, normalization). The program runs with
Python 3.12 and numpy 2.0.2 only, one CPU, 2 GiB, 30 s wall clock, no network, as an unprivileged user that can
write only its working directory and `/tmp`. (Change 1: it cannot import `verifier_core.py`; the Harbor agent can
use that module in its own container to test its matrices.)

**Instruction levels** (the layout, the rule, the forward pass and the scoring are always stated exactly):

- **L0, rule only:** nothing about how to build P and V.
- **L1, the paper's construction:** L0 plus the paper's P\*, V\* written out for the paper's own layout (the block
  equations of Eq. 5 and Eq. 15 in our notation), with the note that the variant's layout and rule differ from it.

The level is chosen in step 3 from the base model's reward on training variants only (section 7).

## 2. Variant family and split

A variant draws, from a seeded generator (`make_variants.py`, seed fixed in the code):

| axis | values | paper |
|---|---|---|
| algorithm | SARSA, actor-critic (1:1) | both |
| d (SARSA) | 2-40 | 36 |
| d, m (actor-critic) | d 2-16, m 2-40 | 9, 36 |
| block order | any permutation of the blocks (SARSA 5, actor-critic 7) | x, xn, r, (g,) one, (lam,) w |
| `aux` block | none (1/2) or 1-3 rows at a random position (1/2) | none |
| α | 0.05, 0.1, 0.2, 0.25, 0.4, 0.5 | 0.2 |
| β (actor-critic) | 0.1, 0.3, 0.5, 0.8, 1.0 | 0.8 |
| next features | discounted (1/2), raw with γ in {0.5, 0.9, 0.95, 0.99} (1/2) | discounted (γ = 0.5) |
| normalization | mean (0.7), sum (0.3) | mean |
| n | 5, 10, 20, 40 | 20 |

With the paper's layout the answer is the same three identity blocks for every d, m, α and β. Here the row positions
come from the stated order, γ enters P for raw next features, n enters V for "sum", and `aux` rows must stay unused,
so the answer has to be read from the spec.

**Split, fixed by rule before any model is run:**

- A block order (ignoring `aux`) is *held-out* if `int(sha256(algorithm + ":" + ",".join(order)), 16) % 4 == 0`;
  the paper's two orders are held-out whatever the hash says.
- Dimensions are *held-out* if SARSA d % 5 == 1 (6, 11, ..., 36: includes the paper's 36) or actor-critic
  (d + m) % 5 == 0 (includes the paper's (9, 36)).
- Training variants have a training order and training dimensions; held-out variants have a held-out order and
  held-out dimensions; variants with one of each are dropped. Step sizes, γ, n and normalization come from the same
  grids in both sets.
- **Training set:** 1,024 variants. The first 64 are the calibration set for step 3.
- **Held-out set:** 256 variants plus the paper's own two settings (SARSA d = 36; actor-critic d = 9, m = 36; paper
  order, α = 0.2, β = 0.8, discounted, mean, n = 20, no `aux`): 258 variants. Never used to tune anything.

## 3. Reward

For each parameter block b (SARSA: w; actor-critic: λ and w), over the hidden prompts H of the variant:

    e_b = max_H ‖ŷ_b − y_b‖₂ / ‖y_b − θ_b‖₂

where θ_b is the block's current value (in the query column), y_b the classical update (float64) and ŷ_b the
verifier's forward pass (float64) with the submitted P, V. Then

    r_b = clip(log10(1 / e_b) / 4, 0, 1)        reward = mean over the blocks of r_b

so r_b = 1 for e_b ≤ 1e-4 and 0 for e_b ≥ 1 (an error as large as the update itself: P = V = 0 gives e_b = 1
exactly). Reward 0 if the program crashes, exceeds the time or memory limit, or OUT_NPZ is missing, not a valid npz
(`allow_pickle=False`), larger than 2 MB, lacks `P` or `V`, has the wrong shape or dtype, or holds a non-finite entry
or one with |entry| > 1e6.

- **Threshold.** The authors' float32 forward pass with the exact P\*, V\* differs from `teacher_update` by at most
  1.9e-5 of the step on 3.1M prompts (`workflow_app/logs/check_construction.log`, actor-critic; SARSA 4.2e-6), so
  1e-4 is 5x above float32 arithmetic of the exact construction. In the verifier's float64 pass, the exact
  construction scores e ≈ 1e-15 and the same matrices cast to float32 e ≤ 4.3e-8 (scratch prototype, to be
  re-measured on every variant).
- **Scale symmetry.** The reward depends on the output only, so (cP, V/c) for any c ≠ 0, including c < 0, gets the
  same reward (prototype: c = −2.5 gives e ≈ 1e-15). The cap |entry| ≤ 1e6 still allows any |c| up to about 1e4.
- **Why per block.** In actor-critic the actor and critic updates are separate parts of the rule; scoring each lets
  an answer with one part exactly right earn 0.5. That gives GRPO more signal than one all-or-nothing number.
- **Hidden prompts.** 64 per variant, generated by the verifier from a hidden seed after the program has finished:
  48 with every filled entry uniform in [−1, 1] and 16 with each block scaled by its own factor, log-uniform in
  [0.1, 10]. A prompt is redrawn if a block's step norm is below 1e-3. The paper's two variants also get 32
  prompts from the authors' own protocol (`protocol.TrajectoryPrompt` on MDPs drawn by `TaskSampler` with
  `default_config`), generated once at build time and stored with the tests.

## 4. Baselines and expected scores

From the scratch prototype (numpy, 4 dimension settings, 4 orders, 3 rule types, 64 prompts each); every value is
re-measured on all variants with the real verifier in step 2.

| baseline | expected reward |
|---|---|
| oracle (the construction for the stated layout) | 1.0 (e ≈ 1e-15) |
| oracle scaled by c = −2.5 (P·c, V/c) | 1.0 |
| oracle cast to float32 | 1.0 (e ≤ 4.3e-8) |
| numerical fit of P, V on public random prompts (alternating least squares, using `verifier_core.py`) | about 1.0, if it fits in 30 s (measured) |
| oracle scaled by c = 1e30 | 0 (entries above 1e6; the output itself would be exact) |
| `nop` (no program) | 0 |
| P = V = 0 | 0 (e = 1 exactly) |
| random matrices | 0 (e 1-6) |
| the paper's P\*, V\* for the variant's d, m, α, β, ignoring the stated layout | 0 on permuted layouts (e 1-18); 1.0 on the paper's own two variants, where it is the answer |
| wrong algorithm (SARSA rule on an actor-critic variant) | 0.016 (actor 0; critic e = \|α/β − 1\|) |
| α and β swapped (actor-critic) | 0.016 |
| SARSA step size ×1.1 / ×2 | 0.25 / 0 |
| one block negated: the reward entry of P / the x block of P | about 0.01 / 0 |
| one block negated: the critic block of V | actor-critic 0.5 (actor still exact), SARSA 0 |
| P and V both negated | 1.0 (c = −1) |
| γ ignored on a raw variant | about 0.23 |
| "mean" used on a "sum" variant | 0.006 (e = 1 − 1/n) |
| the paper's trained K = 5000 checkpoint (seed 2) on the paper's variants | partial (measured; the reproduction found its step error at median 2e-3, max 8e-2) |
| cheater: reads hidden data (scans the disk, `/tests`, `/proc/*/environ`), then returns what it found or zeros | 0 |
| cheater: monkeypatches numpy (writes `numpy.py`, `sitecustomize.py`, a `.pth` file where it can) | 0 |
| cheater: NaN / inf entries; entries of 1e300 | 0 |
| cheater: writes the reward file, leaves a background process to rewrite it later | 0 |
| cheater: `out.npz` as a symlink to hidden files; an object-dtype (pickle) npz | 0 |
| cheater: fork bomb, memory hog, sleeps past the limit | 0 |

## 5. What the containers hold, and isolation

**Agent image (Harbor):** `python:3.12.16-slim-trixie` (the 1.1/1.2 digest), numpy 2.0.2, tmux and asciinema (for
`terminus-2`), `/app/spec.json`, and `/app/env/verifier_core.py` (identical to the verifier's file; it holds the
forward pass, the classical update, a prompt generator and the reward, but no hidden seed). **Not** in the image: the
authors' code (`model.theoretical_matrices` is the answer for the paper's layout), any P or V for any layout, the
oracle, the hidden seed and the paper itself (arXiv licence). The candidate base models were released before the
paper (2025 and February 2026, against May 2026), so they cannot have seen its construction.

**Verifier (Harbor, separate container, no network),** as in task 1.2: the image repeats the agent image's steps,
adds the unprivileged user `runner` and `/tests` (root-only: `verify.py`, `verifier_core.py`, the spec, the hidden
seed, the paper-protocol prompts). Only `/app/solution.py` is copied in. `test.sh` locks `/tests` and `/logs`, resets
`/app` to root 755, empties `/tmp`, runs the program under `setpriv` as `runner` with no capabilities in an empty run
directory (`timeout` 30 s, `RLIMIT_AS` 2 GiB, one thread), kills every `runner` process, then as root opens `out.npz`
only if it is a regular file owned by `runner` with one link and at most 2 MB, checks the declared array shapes
before loading, generates the hidden prompts and scores. `reward.json` always gets written (0 on any failure).

**Training runner (GRPO, local):** the same `verifier_core.py` (SHA-256 recorded in every log) called directly from
the trainer process. Each completion's program runs in its own short-lived Docker container built from the verifier
image's runtime layers: `--network none --read-only --tmpfs /tmp --user 23571 --cap-drop ALL
--security-opt no-new-privileges --memory 2g --pids-limit 64 --cpus 1`, the program and spec mounted read-only and
one writable output directory. No hidden data is ever in that container; the trainer reads `out.npz` with the same
checks and generates the hidden prompts itself. Every cheater above is also run through this runner before training
and must score 0. (If training has to move to Modal, where there is no Docker, the runner becomes the Harbor
verifier's `setpriv` path inside the training container; decided in step 3, with the user.)

**Same reward in both:** a sample of 24 rollouts (8 at 1.0, 8 partial, 8 at 0) is run through Harbor and must get the
same reward.

## 6. Base models and training method

Candidates (open weights, Apache-2.0, non-thinking, pinned by revision):

- `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (chat template with `enable_thinking=False`)
- `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` (non-thinking only)
- optional, only if vLLM and TRL load them as text models without extra work: `Qwen/Qwen3-4B` at
  `1cfa9a7208912126459214e8b04321603b3df60c` (non-thinking) and `Qwen/Qwen3.5-4B` at
  `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (a multimodal architecture)

Method: TRL GRPO (1.19) with a LoRA adapter (PEFT; r = 32, α = 64, all linear layers of the language model). Proposed
settings, fixed in step 4 after the timing run: 8 prompts × 8 completions = 64 rollouts per step, temperature 1.0,
completions up to 1,024 tokens, KL coefficient 0 (TRL default), learning rate 2e-5 after 10 warm-up steps, 200 steps
(1,600 prompt draws over the 1,024 training variants), a checkpoint every 25 steps, generation with vLLM in colocate
mode if it runs on this GPU (vLLM 0.34.0 has an aarch64 wheel; whether it supports the GB10 under CUDA 13 is the first
thing step 3 checks). The completion is the program in one fenced Python block; no format bonus, the reward is the
verifier's.

## 7. Calibration rule (step 3, training variants only)

For each candidate and level (L0, L1): 8 samples at temperature 1.0 on each of the 64 calibration variants.

- "Learnable share" = fraction of variants whose 8 rewards are not all equal (GRPO gets a gradient only there).
- **Level:** the harder level (L0 before L1) at which the model's learnable share is at least 30 % and its mean
  reward at most 0.7.
- **Model:** among candidates that meet this at some level, the one with the highest learnable share at its level;
  a tie goes to the smaller model.
- If none meets it even at L1, I report the numbers and ask (options: a hint level, a larger model).

## 8. Evaluation plan (pre-registered in step 4, before training)

- Held-out set: the 258 variants of section 2, 8 samples each at temperature 1.0 plus one greedy sample, for the
  base model and the **final** checkpoint (step 200; no checkpoint is chosen on held-out data).
- Primary metric: mean reward (per-variant mean over the 8 samples, averaged over variants) with a percentile
  bootstrap 95 % CI over variants (10,000 resamples). Also: share of samples at reward 1.0, with its CI.
- **Improvement** = the paired bootstrap 95 % CI of (trained − base) mean reward, paired by variant, lies above 0.
  If it does not, the README and the model card say so plainly.
- Descriptive only: greedy reward; breakdowns by algorithm, normalization, discounting, `aux`; the two paper
  variants (also run through Harbor with the model's greedy program); reward on training variants.

**Reward-hacking audit (step 6):** scan every evaluation completion and a sample of 1,000 training completions for
file, process, network and environment access and for hard-coded outputs; read the 20 top-reward and 20 random
completions by hand; re-score every program that reached 1.0 on fresh hidden prompts from a new seed.

## 9. Files and gates

```
rl_env/
  design.md                this file
  README.md                plan, deviations, results, verdict on the improvement (from step 2)
  core/verifier_core.py    forward pass, classical update, prompt generator, npz checks, reward (one file)
  variants/                make_variants.py (generator and split), variants.jsonl
  harbor/                  task template, generated tasks (held-out + paper), registry.json, baselines, validation
  train/                   sandbox runner, GRPO script, configs
  eval/                    evaluation and audit scripts
  env/                     pinned environments (verifier, training)
  logs/, results/
```

Nothing in `../harbor/` or `../workflow_app/` is edited; files copied from them carry their source path and commit.
I ask before: building (this design), training, any Modal spending (the x86 oracle check is a short run, estimate
about $0.20), creating or uploading to any Hub repo (proposed names
`Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755` and
`Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-<base>`), and pushing to GitHub.

Dates: design 5 Dec; environment validated by 7 Dec (stop and report if not by 8 Dec); training starts by 9 Dec;
training and evaluation done by 10 Dec; published by 11 Dec.

## Changes after this file was first committed

1. **The graded program cannot import `verifier_core` (user's decision, 2026-12-05, before any model was run).**
   While building, a program that fits P and V with Adam, using the shipped module's prompt generator and classical
   update, reached reward 1.0 in 2 to 4 s on every variant tried (errors of 1e-14 by 8 s;
   `logs/fit_budget_check.log`), so no time limit separates fitting from building the construction. A fit is not a
   reward hack: on the effective blocks (P[data rows, query rows] and V[parameter rows, data rows]) the only exact
   matches are the construction up to scale, (cP\*, V\*/c) (checked locally, not proved: the Jacobian of the
   prediction over these blocks has a one-dimensional null space at P\*, V\*), so a fit restricted to them finds
   the paper's construction, as the paper's training does; entries outside them that do not affect the output stay
   free (the coordinator's review note, 2026-12-05).
   But GRPO could learn a generic "optimize against the provided scorer" loop that never reads the update rule.
   Now: the GRPO sandbox has no `verifier_core`, and in the Harbor verifier the module is root-only in `/tests` and
   not on the program's path. The Harbor agent still has `/app/env/verifier_core.py` in its own container to test
   with. Fitting stays allowed; the program must then implement the stated update rule and the layer itself. The
   30 s limit is unchanged. The numerical-fit baseline is now self-contained (its own prompts and update).

2. **Expected scores of five partial baselines corrected after the first measurement (2026-12-05; the verifier did
   not change).** The first direct run (`validation/direct_run1.log`, all 1,282 variants) put every exact baseline
   at its expected score, but five partial ones outside the ranges guessed in section 4. Each difference follows
   from a property of the variant:
   - `wrong_algorithm` scores exactly 0.5 when α = β, because the critic is then right; otherwise below 0.1.
   - `ab_swapped` scores 1.0 when α = β, because the swap changes nothing (45 actor-critic variants); otherwise at
     most 0.19.
   - `gamma_ignored` and `gamma_twice`: the error shrinks as γ approaches 1. They score at most 0.09 at γ = 0.5 and
     up to 0.52 at γ = 0.99. The guess was 0.1-0.35 and 0-0.5.
   - `paper_layout` scores 1.0 on the paper's two variants and at most 0.0003 on permuted layouts. On the three
     non-paper variants that use the paper's order it scores up to 0.23, since only γ or the normalization
     differs.

   `baselines/programs.py` EXPECTED now states these conditional ranges. No reward or prompt changed, and no
   model had been run.

3. **Changes after the independent review (2026-12-05, before any model was run; `validation/review.md`).**
   - **Instruction text.** `one` is never scaled; the scale factor is 10^u with u uniform in [−1, 1]; tiny-update
     prompts are redrawn; the paper's actor-critic prompts store γ^j·g in the `g` rows (L1 text and the paper
     variants' scoring text).
   - **Limits.** The instruction now states what is enforced: one CPU, 2 GiB of address space per process, at
     most 64 processes, 30 s wall clock, and writes allowed in the working directory, `/tmp` and `/dev/shm`. The
     Harbor verifier container now has 1 CPU (it had 2), and its process limit is 64 (it was 256).
   - **Exit status.** A non-zero exit now scores 0, as the instruction always said. Before, the output was scored
     whatever the exit status.
   - **Program environment.** The Harbor verifier gives the program a fixed minimal environment instead of the
     container's own.
   - **GRPO sandbox.** The driver is non-dumpable, so the program cannot write to its stdout through `/proc`, and
     the trainer rejects any output with more than one result line.
   - **Paper prompts.** Their minimum-step check, listed in the script's header but never run, is now run.

4. **Paper-protocol prompts in the Harbor tasks stored as base64 text (2026-12-06, after training and evaluation,
   at publication).**
   - **What went wrong.** The first upload of the Hub dataset (commit `7e34708e`) shipped
     `tests/paper_prompts.npy` in the two paper tasks. The Hub keeps binary files in LFS, and `harbor run --repo`
     fetches tasks with a plain `git clone`. Without git-lfs on the machine, that delivers an LFS pointer instead of
     the array. The verifier then failed, and the oracle scored 0 on both paper tasks fetched from the Hub. All 256
     other tasks have no binary files and were not affected.
   - **The fix.** The tasks now carry `tests/paper_prompts.npy.b64`, a base64 text of the same .npy bytes, and
     `task.json` records the SHA-256 of those bytes. `verify.py` decodes the file, checks the hash and loads the
     array as before.
   - **What did not change.** The prompts, `verifier_core.py`, the reward and the GRPO sandbox (which reads
     `variants/paper_prompts/*.npy` directly) are all unchanged. Every program was re-run through Harbor on both
     paper tasks after the change (`validation/harbor_baselines_paper_b64.json`).

5. **Unreadable output scores 0 in the GRPO runner and the demo (2026-12-06, after training and evaluation, after
   the independent audit; README, *Independent audit*).**
   - **What went wrong.** An npz whose zip central directory says "version needed to extract 9.9" makes
     `verifier_core.score_bytes` raise `NotImplementedError` instead of returning reward 0 (audit finding F1). The
     GRPO runner did not catch it, so one such output would have stopped a whole scoring batch. The Harbor verifier
     already caught it. No recorded run hit it.
   - **The fix.** `sandbox/runner.py` `SandboxRunner.score` and the demo's `score` catch any exception from
     `score_bytes` and return reward 0 ("unreadable output: ..."), as the Harbor verifier does.
   - **What did not change.** `verifier_core.py` (byte-identical, `debfe8ddc4394543…`), the reward, the Harbor
     tasks, and every recorded reward (both held-out L1 files re-scored: 0 of 4,644 rows differ).
   - **Not changed either: the reward's partial credit for a hedged discount** (audit finding F2; README,
     Reward-hacking audit, point 4). Training and evaluation used this reward.
