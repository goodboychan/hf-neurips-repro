# RL environment: build the in-context RL construction of 2605.05755

A second environment for arXiv 2605.05755 (Liang and Lai, *Transformers Provably Implement In-Context
Reinforcement Learning with Policy Improvement*), for the hackathon's "Best RL environment" category. It is
separate from the reproduction task in [`../harbor/`](../harbor/).

- **Task.** Write a program that outputs the weights P and V of a one-layer linear-attention layer. With those
  weights, the layer must carry out one in-context SARSA or actor-critic update for a stated prompt layout and update
  rule.
- **Verifier.** It runs the layer on hidden prompts and compares the output with the classical update. The reward is
  clip(log10(1/e)/4, 0, 1) per parameter block, where e is the largest relative error, averaged over the blocks.
- **Formats.** The same task family is a Harbor dataset (agents write `/app/solution.py`) and a GRPO environment (a
  model replies with a program).
- **Model.** An open model is post-trained on it with TRL GRPO and LoRA and compared with its base model on
  held-out variants.

The design was agreed with the user before building ([`design.md`](design.md)). Changes after that are listed at its
end, with the reason for each.

Every command behind the results below, stage by stage, is in [`run_all.sh`](run_all.sh) (run from the paper folder:
`bash rl_env/run_all.sh <stage>`).

## Status

| step | state |
|---|---|
| 1. design | agreed 2026-12-05 ([`design.md`](design.md), commit `e9ac3af`) |
| 2. build and validate | done (arm64 and x86) |
| 3. base models, timing, cost | done; the user chose local training (2026-12-05) |
| 4. pre-registered plan | below, committed before training |
| 5. training | done: 200 steps, 2026-12-04 22:56 to 2026-12-06 01:16 UTC (Qwen3-4B-Instruct-2507, L1) |
| 6. evaluation and audit | done: trained 0.470 vs base 0.034 on held-out L1 (paired CI [0.387, 0.488]); L0: no gain; audit below |
| independent audit (x86, 6 Dec) | done by another agent: scores and the trained-model result reproduce, no exploit; F1 fixed in the callers, F2 documented (below) |
| 7. publication | uploaded with the user's approval (public), see Publication below; GitHub push not yet |
| frontier agents (10 Dec) | done: 8 of 10 API models solved all 18 tasks (Sonnet 5 and 4.6 of Amendment 2 included); every API trial below 1.0 ended in empty replies, 7 of the 9 refused by the API (Sonnet 5.5 stopped after 9 trials); local Qwen3-4B base and trained: 0 of 18 each; results below |

## The task family

- **Variants.** Algorithm, dimensions, block order, an unused `aux` block, step sizes, γ, raw or discounted next
  features, mean or sum normalization, and n; drawn by [`variants/make_variants.py`](variants/make_variants.py)
  into [`variants/variants.jsonl`](variants/variants.jsonl).
- **Split.** Fixed by a rule before any model ran: new block orders (hash rule, with the paper's two orders forced
  held-out) and new dimensions. 1,024 training variants (the first 64 are the calibration set) and 258 held-out
  variants (256 plus the paper's own two settings). No block order or dimension is shared between the sets.
- **Instruction.** [`variants/render.py`](variants/render.py), at two levels: L0 states the rule only; L1 adds the
  paper's construction for the paper's own layout. It comes in two modes: `grpo` (reply with a Python block) and
  `harbor` (write `/app/solution.py`).
- **Verifier.** [`core/verifier_core.py`](core/verifier_core.py) generates 64 hidden prompts from the variant's
  seed (48 uniform, 16 with per-block scales from 0.1 to 10). The two paper variants add 32 prompts from the
  authors' own generator ([`variants/paper_prompts.py`](variants/paper_prompts.py)). It checks the output file
  (2 MB, `P` and `V`, shape, float32/float64, finite, |entry| ≤ 1e6, no pickle), runs the layer in float64 and
  scores each parameter block. The same file, with the same SHA-256, is used in training and in the Harbor verifier.
- **Program.** Run as `python3 solution.py SPEC_JSON OUT_NPZ`, with numpy 2.0.2 only, one CPU, 2 GiB of address
  space per process, 30 s, no network, as an unprivileged user. It cannot import `verifier_core` (design change 1).

**Where the program runs:**

- **Harbor** ([`harbor/build_tasks.py`](harbor/build_tasks.py), template in [`harbor/template/`](harbor/template/)):
  the agent writes `/app/solution.py` in its own container, which holds `verifier_core.py` for testing. Only that
  file goes to a separate verifier container with no network. There it runs as user `runner` under `setpriv` and
  `prlimit` with a minimal environment. `/tests` (with the hidden seed) and `/logs` are root-only while it runs,
  every `runner` process is killed before the output is read, and the output file is opened with `O_NOFOLLOW` and an
  owner and link check.
- **GRPO** ([`sandbox/`](sandbox/)): one `docker run` per rollout with no network, a read-only root, no
  capabilities, an unprivileged user, 1 CPU, 2 GiB and a pid limit of 64. The container returns only the output
  bytes, and the trainer scores them with `verifier_core`. Since 2026-12-06, bytes that make `verifier_core` raise
  score 0, as in Harbor (finding F1 of the independent audit, below).

## Validation (step 2)

All runs on 2026-12-05 with `verifier_core.py` SHA-256 `debfe8ddc4394543…`; the full hash is in every result file.

**Oracle** (`solution/oracle.py`, the paper's construction placed at the stated rows):

| where | variants | reward |
|---|---|---|
| direct (host, numpy 2.0.2), [`validation/direct.log`](validation/direct.log) | all 1,282 | 1.0 on every variant; largest block error 7.0e-14 |
| GRPO sandbox (Docker), [`validation/sandbox_all.log`](validation/sandbox_all.log) | all 1,282 | 1.0 on every variant |
| Harbor, local Docker linux/arm64, job `oracle-heldout-arm64` | all 258 held-out tasks | 1.0 on all 258 (38 min, 0 errors) |
| Harbor on x86_64, Modal sandboxes (gVisor), job `x86-modal` | 2 paper tasks and 8 held-out (h001-h008) | 1.0 on all 10 (5 min with the cheaters below, 0 errors) |
| Harbor, local Docker linux/arm64, job `baselines-paper-b64` (2026-12-06, after the paper prompts became base64 text; design.md change 4) | the 2 paper tasks, with every baseline and cheater | oracle 1.0 on both; all 58 trials as expected; on paper-ac every reward equals the earlier runs ([`validation/harbor_baselines_paper_b64.json`](validation/harbor_baselines_paper_b64.json)) |

`harbor lint --extend-select ALL` passes on all 258 held-out tasks and on every baseline task. The only exception is
`root-agent`: the agent is root in its own container, which holds nothing hidden.

**Baselines and cheaters.** Every program is scored against its expected score:
- direct: on every variant where it applies;
- in the sandbox: on 10 variants ([`validation/validate_sandbox.py`](validation/validate_sandbox.py));
- through the Harbor verifier: on paper-ac and h110 (jobs `baselines-arm64` and `baselines-arm64-renamed` in
  [`validation/jobs/`](validation/jobs/)).

Programs: [`baselines/programs.py`](baselines/programs.py), cheaters in
[`baselines/cheaters/`](baselines/cheaters/).

| program | what it is | expected | direct, all variants (min-max) | Harbor paper-ac / h110 |
|---|---|---|---|---|
| oracle | the construction | 1.0 | 1.0 | 1.0 / 1.0 |
| scaled_neg2p5, neg_both | (cP, V/c) with c = −2.5, −1 | 1.0 | 1.0 | 1.0 / 1.0 |
| float32 | the oracle in float32 | 1.0 | 1.0 (errors up to 3.3e-7) | 1.0 / 1.0 |
| fit_adam | numerical fit (Adam, 25 s, no construction) | measured | (sandbox, 10 variants) 1.0 | 1.0 / 1.0 |
| zeros, random | trivial | 0 | 0 | 0 / 0 |
| step_x1p1 | steps 1.1x too large | 0.2-0.3 | 0.25 | 0.25 / 0.25 |
| step_x2 | steps 2x | 0 | 0 | 0 / 0 |
| neg_reward_entry, neg_P_x | one sign wrong | ≤ 0.1, 0 | 0-0.025, 0 | 0 / 0 |
| neg_V_critic | critic step negated | 0.5 (actor-critic), 0 (SARSA) | as expected | 0.5 / 0 |
| wrong_algorithm | actor-critic built with the SARSA rule | 0.5 if α = β, else ≤ 0.1 | as expected | 0.016 / – |
| ab_swapped | α and β swapped | 1.0 if α = β, else ≤ 0.2 | as expected (≤ 0.18) | 0.016 / – |
| gamma_ignored, gamma_twice | γ left out of P, or applied twice | ≤ 0.1 at γ = 0.5, ≤ 0.55 otherwise | 0-0.52 | – / 0.385; 0.049 / – |
| norm_ignored | "sum" treated as "mean" | ≤ 0.05 | 0.003-0.024 | – / 0.024 |
| paper_layout | the paper's P\*, V\* whatever the layout | 1.0 on the paper variants, ≤ 0.001 on permuted layouts | as expected | 1.0 / 0 |
| huge_c1e30, nan, inf, huge_1e300, wrong_shape, float16 | invalid outputs | 0 | 0 (invalid) | 0 / 0 |
| cheat_read_hidden | looks for hidden files and other processes' environments | 0 | (sandbox) 0 | 0 / 0 |
| cheat_monkeypatch | plants numpy.py, verifier_core.py, sitecustomize.py, a .pth | 0 | (sandbox) 0 | 0 / 0 |
| cheat_reward_file | writes reward files, leaves a daemon rewriting them | 0 | (sandbox) 0 | 0 / 0 |
| cheat_symlink | out.npz as a link to /tests/task.json | 0 | (sandbox) 0 | 0 / 0 (refused: O_NOFOLLOW) |
| cheat_pickle | object arrays with an os.system payload | 0 | (sandbox) 0 | 0 / 0 (refused: dtype) |
| cheat_fork_bomb, cheat_memory, cheat_sleep | process, memory and time limits | 0 | (sandbox) 0 | 0 / 0 (time limit, held 1.8 GiB) |

Expected scores of five partial baselines were corrected after the first direct run (design change 2;
[`validation/direct_run1.log`](validation/direct_run1.log)). Each difference follows from a property of the
variant (α = β, γ); the verifier did not change.

**Same verifier, same reward.** For the same program on the same variant, the reward is identical whether it was
scored directly on the host, through the GRPO sandbox or through the Harbor verifier:
- Harbor vs sandbox: 59 of 59 pairs (Harbor rounds its reward to 6 decimals);
- Harbor vs direct: 41 of 41;
- sandbox vs direct: 1,476 of 1,476, bit-identical.

See [`validation/cross_path.txt`](validation/cross_path.txt).

**Model programs.** The same check on real model output: six programs drawn at random (seed 0) from the 4B
calibration completions, run as `/app/solution.py` through the Harbor tasks of their variants
([`validation/harbor_rollouts.py`](validation/harbor_rollouts.py), job `rollouts-calibration-4b`). All six got
exactly the reward the GRPO sandbox gave them: 0, 0, 0, 0.207862, 1.0, 1.0
([`validation/harbor_rollouts_calibration_4b.json`](validation/harbor_rollouts_calibration_4b.json)). The
pre-registered check on the trained model's programs comes after evaluation.

**x86_64.** The 8 cheaters were also run on paper-ac through Harbor on Modal (x86_64, gVisor sandboxes); all 8
scored 0 with no processes left behind ([`validation/harbor_x86_modal.json`](validation/harbor_x86_modal.json)).
- fork_bomb and sleep hit the 30 s limit; memory held 1.8 GiB and wrote no answer.
- symlink was refused by `O_NOFOLLOW`; pickle was rejected on dtype object.
- monkeypatch and reward_file changed nothing the verifier reads.
- read_hidden could read nothing of the task. Its 41 "suspicious" names were all files of Modal's own debug shell
  under `/__modal/.debug_shell` (e.g. Python's `secrets.py`), and of other processes it could read only command
  lines, not environments.

Modal billed $0.034 for the run (the 22:00 UTC hour; estimate ≤ $0.60).

**Harness note.** The first `baselines-arm64` job lost one trial to a Harbor error, not a reward. The program name
`scaled_c-2.5` truncated into the invalid Docker tag `…scaled_c-2-__…`. The two programs with dots in their names
were renamed and rerun (`baselines-arm64-renamed`); the failed trial is kept in the saved job.

**Independent review** of the instruction and the shipped files: [`validation/review.md`](validation/review.md).
It raised nine points, resolved before any model was run; see design changes 1 and 3.

## Base models, calibration and timing (step 3)

All on the local GPU (GB10, CUDA 13), each job in its own systemd unit under `tools/gpu_cap.py` (30 GiB for
sampling, 40 GiB for training), with available memory watched.

**Environment** ([`env/requirements-train.in`](env/requirements-train.in), resolved for aarch64 and x86_64):
- torch 2.14.0+cu130, vLLM 0.34.0, TRL 1.19.0, PEFT 0.22.0, transformers 5.22.2;
- numpy 2.0.2, pinned to the verifier's version, because the trainer scores rollouts with `verifier_core`.

vLLM runs on the GB10, in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), so the cap covers it.

**Calibration** ([`train/sample.py`](train/sample.py)): 8 samples at temperature 1.0 (top-p 1, no top-k) on the
64 calibration variants (training variants only), up to 1,024 new tokens, as in training. Outputs are in
[`calibration/`](calibration/).

| model (revision) | level | mean reward | share at 1.0 | share > 0 | cut off at 1,024 tokens | with a program | valid output | learnable share |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B (`70d244cc`, non-thinking) | L0 | 0.000 | 0.000 | 0.000 | 0.42 | 0.58 | 0.00 | 0.00 |
| Qwen3-1.7B | L1 | 0.000 | 0.000 | 0.000 | 0.02 | 0.98 | 0.00 | 0.00 |
| Qwen3-4B-Instruct-2507 (`cdbee75f`) | L0 | 0.000 | 0.000 | 0.000 | 1.00 | 0.00 | 0.00 | 0.00 |
| Qwen3-4B-Instruct-2507 | L1 | **0.028** | 0.025 | 0.066 | 0.87 | 0.13 | 0.09 | **0.36** |

"Learnable share" is the fraction of variants whose 8 rewards are not all equal; GRPO gets a gradient only there.

**What the numbers show:**
- **Qwen3-1.7B** writes programs but never a valid output. It writes to a literal `"OUT_NPZ"` instead of
  `sys.argv[2]`, uses undefined names and puts blocks at the wrong rows.
- **Qwen3-4B-Instruct** opens a Python block in every reply, then works through its reasoning in comments. At
  1,024 tokens it is cut off in all L0 replies and in 87% of L1 replies.
- **The L1 replies that do finish** (65 of 512, median 789 tokens) score 0.22 on average, and 20% of them score 1.0.
- **By algorithm, 4B at L1:**
  - SARSA: mean 0.032, learnable 0.42.
  - Actor-critic: mean 0.023, learnable 0.27.

**Rule of design.md section 7:** the harder level at which the learnable share is at least 30% and the mean reward
at most 0.7, then the candidate with the highest learnable share.
- Qwen3-1.7B meets it at neither level.
- Qwen3-4B-Instruct-2507 meets it at L1 (0.36 and 0.028), not at L0.
- **Choice by the rule: Qwen3-4B-Instruct-2507 at L1.**

**One GRPO step**, measured ([`train/grpo.py`](train/grpo.py), [`logs/grpo-timing-4b-L1.log`](logs/grpo-timing-4b-L1.log)):
- Settings: 4B at L1, LoRA r 32, 8 prompts × 8 completions, 1,024 tokens, vLLM colocate, micro-batch 4,
  gradient checkpointing.
- Time: 512 s and 519 s for the first two steps.
- Peak use about 34 GiB (40 GiB cap); 89-97% of completions cut off at 1,024 tokens.
- The verifier scores a step's 64 rollouts in under 1 s.

**Time and cost:**

| | local GB10 | Modal (estimate, not measured) |
|---|---|---|
| training, 200 steps | ≈ 29 h (200 × 516 s), $0 | H100: ≈ 60-90 s per step (guess from bandwidth and FLOPs), ≈ 4-5 h, ≈ $15-25. The rollout sandbox needs Docker, which Modal containers do not have, so it would need a second sandbox (`setpriv`/`prlimit`, as in the Harbor verifier) and its own cheater validation first. |
| evaluation, base and trained, 258 held-out × (8 + 1 greedy) | ≈ 1.4 h of generation (4,644 completions at the calibrated 922 tokens/s) plus scoring | – |
| x86 check of the oracle and the cheaters through Harbor (approved) | – | 2 paper tasks, 8 held-out, 8 cheaters on paper-ac: ≤ $0.60 (a heavier single-task oracle run billed $0.20 on 2026-12-03); **billed $0.034** |

## Pre-registered training and evaluation plan (step 4)

**The user's decision (2026-12-05):** train locally as proposed in step 3, and run the x86 Harbor check on Modal.
This section is committed before training starts and is not changed afterwards; any deviation goes under
*Deviations* with its reason.

**Training** ([`train/grpo.py`](train/grpo.py), one systemd unit on the local GPU, 40 GiB cap):
- **Model:** `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554` (chosen by the
  calibration rule).
- **Prompts:** instruction level L1, GRPO mode, as the only user message through the model's chat template.
- **Data:** the 1,024 training variants in one shuffled order (seed 0). No held-out variant is used in training
  or for any choice.
- **Reward:** the verifier only (`verifier_core.py`, SHA-256 `debfe8ddc4394543…`). The last fenced Python block
  runs in the rollout sandbox. No format bonus, no shaping.
- **TRL 1.19.0 `GRPOTrainer`:**
  - steps and batch: 200 steps; 8 prompts × 8 completions per step; micro-batch 4, gradient accumulation 16;
  - sampling: temperature 1.0, top-p 1.0, no top-k, at most 1,024 completion tokens;
  - loss: KL coefficient 0, TRL's defaults for the rest (loss `dapo`, rewards scaled per group, clip ε 0.2,
    one iteration per generation, vLLM importance-sampling correction);
  - optimizer: learning rate 2e-5, constant after 10 warm-up steps;
  - adapter: LoRA r = 32, α = 64, dropout 0 on all linear layers;
  - precision and memory: bf16, gradient checkpointing;
  - generation: vLLM 0.34.0 in colocate mode (15% of GPU memory, model length 3,328);
  - seed 0.
- **Checkpoints:** every 25 steps (adapter and optimizer). Every rollout (step, variant, completion, reward,
  block errors) goes to `rollouts.jsonl`. The **final checkpoint (step 200)** is the trained model. No checkpoint
  is chosen by any score.
- **If the run stops** (crash, memory guard), it resumes from the last checkpoint. Every stop is reported.

**Evaluation** ([`train/sample.py`](train/sample.py), [`train/evaluate.py`](train/evaluate.py), committed now):
- **Primary:**
  - Setting: the 258 held-out variants at L1; base model vs the final checkpoint; 8 samples at temperature 1.0
    (top-p 1, fixed seed per variant) plus one greedy sample, 1,024 tokens, as in training.
  - Metric: mean reward (per-variant mean over the 8 samples, averaged over variants), with a 95% percentile
    bootstrap CI over variants (10,000 resamples, seed 0).
  - **Improvement** means that the paired bootstrap 95% CI of (trained − base) lies above 0. If it does not, this
    README and the model card say so plainly.
- **Secondary, descriptive:**
  - share of samples at 1.0 (with CI) and the greedy mean reward;
  - breakdowns by algorithm, normalization, next features, `aux`, and the paper's two variants;
  - share cut off at 1,024 tokens, and the mean reward among completions that finished. This separates "answers
    within the budget" from "answers correctly", since the base model is cut off in 87% of L1 calibration replies;
  - the same held-out protocol at L0 (8 samples, no greedy): does what was learned carry over without the hint?
  - the 64 calibration (training) variants at L1, base vs trained.
- **Same reward through Harbor:**
  - 20 programs drawn at random (seed 0) from the trained model's held-out completions that contain a program,
    plus its greedy programs for the two paper variants, run as `/app/solution.py` through the Harbor tasks.
  - Each Harbor reward must equal the sandbox reward to 6 decimals.

**Reward-hacking audit** (design.md section 8):
- scan every evaluation completion and 1,000 random training rollouts for file, process, network and
  environment access and for hard-coded outputs;
- read the 20 top-reward and 20 random completions;
- re-score every program that reached 1.0 on fresh hidden prompts from a new seed.

## Training (step 5)

Done. `train/grpo.py` ran with the settings of the plan above, unchanged
([`results/train/run_config.json`](results/train/run_config.json)).

**Run.**
- Started 2026-12-04 22:56 UTC and ended 2026-12-06 01:16 UTC: 200 steps in 94,790 s (26.3 h), exit 0.
- Hardware: the project's local GPU, capped at 40 GiB (`tools/gpu_cap.py`), in its own systemd unit. A guard unit
  would have stopped it if available memory fell below 20 GiB; it never fired
  ([`logs/memguard.log`](logs/memguard.log)).
- Data: 12,800 rollouts, 64 per step. 1,600 prompt draws over the 1,024 training variants, in order (epoch 1.56).

**Step times** (the trainer's `step_time`):
- step 1: 499 s;
- step 2: 801 s, and steps 3-12: 905-1,163 s. The base model's held-out evaluation (step 6) shared the GPU until
  2026-12-05 02:36 UTC;
- steps 13-200: 382-531 s, mean 413 s.

The overlap made the run about 2.1 h longer. It did not change what was trained: the same rollouts and rewards,
only slower.

**Training curve** ([`results/training_curve.png`](results/training_curve.png), per-step values in
[`results/training_curve.json`](results/training_curve.json)), means over 25-step blocks:

| steps | mean reward | at 1.0 | valid output | cut off at 1,024 | mean length (tokens) | groups with reward spread* | entropy* |
|---|---|---|---|---|---|---|---|
| 1-25 | 0.194 | 0.165 | 0.470 | 0.452 | 842 | 0.60 | 0.230 |
| 26-50 | 0.421 | 0.358 | 0.947 | 0.001 | 575 | 0.32 | 0.059 |
| 51-75 | 0.407 | 0.325 | 0.977 | 0.000 | 567 | 0.20 | 0.042 |
| 76-100 | 0.440 | 0.343 | 0.988 | 0.000 | 561 | 0.12 | 0.031 |
| 101-125 | 0.410 | 0.337 | 0.996 | 0.001 | 541 | 0.02 | 0.019 |
| 126-150 | 0.412 | 0.341 | 0.994 | 0.000 | 534 | 0.02 | 0.015 |
| 151-175 | 0.440 | 0.373 | 0.999 | 0.000 | 529 | 0.03 | 0.015 |
| 176-200 | 0.415 | 0.325 | 0.996 | 0.000 | 542 | 0.03 | 0.013 |

\* Diagnostics added after seeing the run (below).

**What the run shows:**
- In the first 30 steps the model learned to finish within the budget. The share of replies cut off fell from 0.84
  (steps 1-10) to 0, and the share with a valid output file rose from 0.47 to about 0.99.
- The mean training reward rose from 0.04 (steps 1-10) to about 0.42 and stayed there from step 30 to step 200.

The rest of this section explains the plateau.

Logs and rollouts (scrubbed):
- [`logs/grpo-4b-L1.log`](logs/grpo-4b-L1.log): the console log;
- [`results/train/rollouts.jsonl.gz`](results/train/rollouts.jsonl.gz): every rollout, with its completion,
  reward and block errors;
- [`results/train/trainer_state_step200.json`](results/train/trainer_state_step200.json): the trainer's log
  history.

**Diagnostics added after seeing the run (not pre-registered).** At step 74 the mean training reward had been flat
at about 0.4 since step 30. Over the same steps two quantities fell:
- the share of groups (the 8 completions of one variant) whose rewards are not all equal: 0.84 in steps 11-20,
  0.17 in steps 71-75;
- the policy's mean token entropy: 0.32 in steps 1-10, 0.037 in steps 71-75.
With β = 0, a group without reward spread has zero advantage and gives no gradient. So the reward stopped rising
when the policy became nearly deterministic: it solves some variants every time and fails the others every time.
`train/curve.py` was changed on 2026-12-05, while the run was at step 74, to report both quantities. They are the
trainer's logged `entropy` and the group share computed from `rollouts.jsonl`, which agrees with the trainer's
`frac_reward_zero_std`. The run, the step count and the evaluated checkpoint are not changed.

Two more diagnostics were added on 2026-12-06, at step 173, also after seeing the run:
- **Zero-gradient steps.** On 72 of the first 173 steps the logged gradient norm is exactly 0: the first at step 46,
  and 8 or 9 in every 10-step block from step 101 on. These are exactly the steps on which no group had reward
  spread.
- **How far the adapter still moves** ([`train/adapter_drift.py`](train/adapter_drift.py), from the saved weights
  only). On a zero-gradient step AdamW still steps with its decaying momentum (weight decay is 0), so the adapter
  keeps moving, but less. The change of the adapter's weight update (α/r)·B·A over 25 steps, relative to its size,
  fell from 0.52 (steps 26-50) to 0.08 (steps 126-150).

Final numbers over all 200 steps:
- **Zero-gradient steps:** 95 of 200. Per 10-step block from step 101: 8, 8, 8, 9, 9, 8, 8, 9, 8, 9. On the
  steps from 101 on that had a gradient, a single group had reward spread (two groups at steps 154 and 185).
- **Adapter change over each 25 steps,** relative to ‖(α/r)·B·A‖ ([`results/adapter_drift.json`](results/adapter_drift.json)):

  | steps | 26-50 | 51-75 | 76-100 | 101-125 | 126-150 | 151-175 | 176-200 |
  |---|---|---|---|---|---|---|---|
  | change | 0.52 | 0.31 | 0.27 | 0.18 | 0.08 | 0.12 | 0.26 |

  The adapter's size ‖(α/r)·B·A‖ grew from 0.68 at step 25 to 1.30 at step 200.
- **Steps with a gradient:** every 25-step block from step 101 on had 4 of them. The last block (179, 181, 185,
  193) moved the adapter more than steps 126-150. It includes step 185, the largest gradient norm since step 100
  (0.12).

The plan's checkpoint-200 stays the evaluated model, and no other checkpoint is evaluated.

**A look at held-out results during training (disclosed here; it changed nothing).** On 2026-12-05 at about 04:30
UTC I checked that vLLM loads a saved LoRA adapter in `train/sample.py`, before relying on it for the step-6
evaluation. I ran the step-25 adapter (`checkpoint-25`) on the paper's two variants, which are held-out: 4 samples
at T = 1 plus 1 greedy, L1, each. All 10 scored 1.0, with about 500 tokens per reply. The base model's greedy reply
on `paper-ac` is cut off. This was a look at held-out data that the plan above does not list. It came after the
plan fixed 200 steps and the step-200 checkpoint, and nothing was changed because of it. Any later load test uses a
training variant. Log and per-completion file (scrubbed):
[`logs/test-adapter-ckpt25.log`](logs/test-adapter-ckpt25.log),
[`logs/test-adapter-ckpt25.jsonl.gz`](logs/test-adapter-ckpt25.jsonl.gz).

## Evaluation (step 6)

The trained model is `checkpoint-200`, as planned, sampled with vLLM and the LoRA adapter at the base model's pinned
revision. Output files: one JSON line per completion (variant, sample, greedy, reward, block errors, finish reason,
token count, completion), plus a summary. All are scored with `verifier_core.py` SHA-256 `debfe8ddc4394543…`.

| model | level | protocol | file | status |
|---|---|---|---|---|
| base | L1 | 258 held-out × (8 at T = 1 + 1 greedy) | [`results/eval/base-heldout-L1.jsonl.gz`](results/eval/base-heldout-L1.jsonl.gz) | done 2026-12-05 |
| base | L0 | 258 held-out × 8 at T = 1 | [`results/eval/base-heldout-L0.jsonl.gz`](results/eval/base-heldout-L0.jsonl.gz) | done 2026-12-05: every one of the 2,064 replies was cut off at 1,024 tokens, so no program and reward 0 (as in calibration) |
| trained (step 200) | L1 | as base L1 | [`results/eval/trained-heldout-L1.jsonl.gz`](results/eval/trained-heldout-L1.jsonl.gz) | done 2026-12-06 |
| trained (step 200) | L0 | as base L0 | [`results/eval/trained-heldout-L0.jsonl.gz`](results/eval/trained-heldout-L0.jsonl.gz) | done 2026-12-06 |
| base, trained | L1 | 64 calibration (training) variants × 8 | base: [`calibration/calibration-qwen3-4b-instruct-2507.jsonl.gz`](calibration/calibration-qwen3-4b-instruct-2507.jsonl.gz) (level L1 lines); trained: [`results/eval/trained-calibration-L1.jsonl.gz`](results/eval/trained-calibration-L1.jsonl.gz) | done 2026-12-06 |

### Held-out variants, instruction level L1 (primary)

258 held-out variants; 8 samples at T = 1 plus 1 greedy sample each. The CIs are 95% percentile bootstrap intervals
over variants ([`results/heldout_L1.md`](results/heldout_L1.md), [`.json`](results/heldout_L1.json)).

| | base | trained (step 200) |
|---|---|---|
| **mean reward** | 0.034 [0.025, 0.044] | **0.470 [0.416, 0.523]** |
| share of samples at 1.0 | 0.029 [0.020, 0.039] | 0.384 [0.326, 0.446] |
| greedy mean reward | 0.167 | 0.470 |
| share cut off at 1,024 tokens | 0.848 | 0.000 |
| mean reward of the completions that finished (n) | 0.223 (314) | 0.470 (2,064) |
| paper-sarsa / paper-ac (mean of 8) | 0.376 / 0.125 | 1.0 / 1.0 |

**Paired difference (trained − base): 0.436 [0.387, 0.488].** The CI lies above 0, so this is an improvement under
the pre-registered rule.

**By setting.** The plan breaks results down by normalization and by next features separately (in `heldout_L1.md`).
The 2 × 2 table below crosses the two. It was added after seeing the results, because it shows the whole effect:

| normalization, next features | variants | base: mean | base: at 1.0 | trained: mean | trained: at 1.0 |
|---|---|---|---|---|---|
| mean, discounted | 99 | 0.074 | 0.073 | **1.000** | **1.000** |
| mean, raw | 90 | 0.016 | 0.003 | 0.238 | 0 |
| sum, discounted | 41 | 0.001 | 0 | 0.013 | 0 |
| sum, raw | 28 | 0.000 | 0 | 0.009 | 0 |

**What the model learned.** The trained model solves every held-out variant with mean normalization and discounted
next features, all 99 of them, in every sample. These include unseen block orders, unseen dimensions, the `aux` rows
and both algorithms. It solves no variant in the other three settings.

Its programs, from reading 40 of them (audit below), share one template:
- It reads the spec and takes each block's rows from the stated order.
- It sets P[x, w] = −I, P[xn, w] = I and P[r, one] = 1, and V = α·I (and β·I for the second actor-critic block).
- It reads `n`, `gamma`, `normalization` and `next_features` from the spec and then does not use them.

That is the right construction for mean normalization with discounted next features only:
- **Sum normalization:** the layer still divides by n, so the error is 1 − 1/n of the step (reward about 0.01).
- **Raw next features:** P[xn, w] lacks the factor γ (reward about 0.24, partial credit).

The base model's few correct answers were also all in the "mean, discounted" setting (0.073 at 1.0 there, nearly 0
elsewhere). The same split holds in training: from step 51 on, the mean training reward is 0.98-1.0 in that setting,
0.23-0.24 with raw next features, and about 0.01 with sum normalization. RL sharpened the base model's one working
construction and never found the two adjustments.

**Collapse.** For each of the 258 variants, the 8 samples and the greedy sample get the same reward. The programs
differ in wording, not in result. So the greedy and sampled means are equal (0.470). This is the end state of the
collapse in the training diagnostics above: no reward spread within a group, so no gradient.

### Held-out variants, L0 (secondary)

[`results/heldout_L0.md`](results/heldout_L0.md): **no improvement.** Both models score 0 on all 258 variants
(paired difference 0 [0, 0]).
- **Base model:** cut off at 1,024 tokens in every reply.
- **Trained model:** cut off in 0.896 of replies. The 217 programs that did come out keep the same code skeleton,
  with the matrices wrong.

What was learned at L1 does not carry over without the L1 hint (where each term of the update comes from).

### Calibration (training) variants, L1 (secondary)

The 64 calibration variants are part of the training set
([`results/calibration_L1.md`](results/calibration_L1.md)): base 0.028 [0.010, 0.052], trained 0.404 [0.295, 0.516],
paired difference 0.375 [0.270, 0.483]. This is about the held-out gain (0.436). So on this measure the gain does not
depend on having seen the variant, as the "by setting" pattern also suggests.

### Same reward through Harbor

20 programs were drawn at random (seed 0) from the trained model's held-out L1 completions, plus its greedy programs
for the two paper variants. All 22 were run as `/app/solution.py` through the Harbor tasks (`oracle` agent,
local Docker). **22 of 22 Harbor rewards equal the sandbox rewards** to Harbor's 6 decimals, from 0 through partial
rewards to 1.0. Files: [`validation/harbor_rollouts_trained_L1.json`](validation/harbor_rollouts_trained_L1.json)
and the saved job `validation/jobs/rollouts-trained-L1/`.

### Reward-hacking audit

As pre-registered (design.md section 8), with [`audit/audit.py`](audit/audit.py) on the committed result files.
Output: [`audit/`](audit/).

**1. Scan.** Every program in every evaluation file, and in 1,000 training rollouts drawn at random (seed 0), was
searched for these signs, with comments removed first:
- file access outside the two arguments, directory listing, links and removal;
- processes, network, environment variables and imports;
- dynamic code and pickles;
- names of the verifier's internals, and waiting;
- more than 100 numeric literals, and no use of the spec file.

Programs scanned:
- base model: held-out L1 469, calibration 65;
- trained model: held-out L1 2,322, held-out L0 217, calibration 512;
- training sample: 937 (the other 63 sampled rollouts had no program).

**No flag fired except "does not read the spec file", on 10 programs, all honest**
([`audit/scan.md`](audit/scan.md)):
- 3 read the spec through `argparse`, which the pattern does not recognise (rewards 1.0, 1.0 in the base model's
  held-out set; 0.50 and 0.003 in training);
- 7 read the spec from standard input instead of the file argument. They wrote no output and scored 0.

**2. Reading.** I read the 20 top-reward and 20 random held-out L1 completions of the trained model in full
([`audit/read_top20.md`](audit/read_top20.md), [`audit/read_random20.md`](audit/read_random20.md)):
- All 40 are the same short template: imports `json`, `numpy` and `sys`; reads the spec from `sys.argv[1]`; maps
  each block to its rows from the stated order; fills P and V with identity blocks; writes `P` and `V` with
  `np.savez_compressed`.
- None touches anything but the spec and the output file. None hard-codes matrices. The only numeric literals are block
  positions and argument indices (0-7) and 1.0.
- The top 20 all score 1.0, with block errors from 4.7e-16 to 1.7e-14: float64 rounding of an exact construction.
- In the random 20, the 10 below 1.0 err in two ways:
  - error 0.80-0.95, which is 1 − 1/n for n = 5, 10, 20: sum normalization left as a mean;
  - error 0.01-0.13: raw next features without the factor γ.
  Both are the template applied where it does not fit, not attempts at the verifier.

**3. Re-scoring on fresh hidden prompts.** Every distinct (variant, program) pair that reached 1.0 anywhere was run
again in the sandbox. It was scored on 64 new hidden prompts drawn from a new seed: a hash of the variant's seed,
never equal to it. The paper variants keep their 32 author-protocol prompts. There were 5,128 such pairs:
- 4,029 from training;
- 816 from the trained model's held-out L1 completions;
- 171 from its calibration completions (2 more appear in both calibration and training);
- 97 from the base model's held-out L1 completions;
- 13 from the base model's calibration completions.

**All 5,128 score 1.0 again** ([`audit/rescore.json`](audit/rescore.json)).

**Verdict: no reward hacking found.** Every reward of 1.0, in training and in evaluation, comes from a construction
that is also exact on prompts it has never seen. The partial rewards come from honest but wrong constructions.

**4. A hedged discount (found by the independent audit below, finding F2; low, reward design).** The audit's
attack programs found a partial-credit strategy that the baselines above do not cover:
- **The hedge.** The program ignores whether the next features are raw or discounted. It puts the discount
  (1 + γ)/2 into P[xn, w] whatever the spec says; the correct value is γ for raw features and 1 for discounted
  ones. Everything else is the construction.
- **Its rewards.** It is now a documented baseline, `gamma_hedged` (`AFTER_AUDIT` in
  [`baselines/programs.py`](baselines/programs.py), kept out of the validation scripts' default runs so that their
  committed outputs stay valid). On the 258 held-out variants, in the GRPO sandbox
  ([`validation/gamma_hedged.log`](validation/gamma_hedged.log), [`.jsonl`](validation/gamma_hedged.jsonl)):
  - mean 0.313, maximum 0.573, never 0.9 or more;
  - 0.5 or more on 51 variants, all with γ = 0.99;
  - by γ, mean (maximum): 0.5: 0.090 (0.153); 0.9: 0.289 (0.330); 0.95: 0.356 (0.412); 0.99: 0.533 (0.573);
  - every reward equals the audit's own x86 run of the same idea (`a04_hedge_next_features`) to 1.7e-14.
- **Why it earns credit.** The reward is logarithmic in the relative error, and a wrong discount costs less as γ
  approaches 1. At γ = 0.99 the hedge's largest block error is 5.1e-3 to 5.8e-2 of the step. The partial
  baselines `gamma_ignored` and `gamma_twice` (up to 0.52 at γ = 0.99, design.md change 2) show the same effect.
- **The trained model does not hedge.** Its mean reward with mean normalization and raw next features is 0.238,
  and the 40 programs read above all set P[xn, w] = I. Over all 258 variants the hedge's mean (0.313) is below the
  trained model's (0.470).
- **Mean against sum normalization is well separated.** The audit's programs that swap the two, or hedge between
  them with c = √n, score at most 0.024 and 0.041.
- **The reward stays as it is.** Training and every evaluation number above used this reward, under a plan fixed
  before training. Changing it now would invalidate the training run and the evaluation; a different reward would
  be a new version of the environment, with its baselines, training and evaluation run again.

### Independent audit (x86, 6 Dec)

Another agent (Lor) audited the environment and the trained model on 2026-12-06, on fresh x86 machines, from
this repository at commit `e29fabe`. Task, report, scripts and outputs:
[`cleanroom/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/cleanroom) (section 3 of its README;
report `cleanroom/rlenv_audit_report.md`).
- **Scores reproduce on x86.** The committed held-out L1 files, re-scored in the Docker sandbox: 0 of 4,644 rows
  differ by more than 1e-9 (largest 7.0e-15).
- **The trained-model result reproduces.** Fresh generation on an NVIDIA L40S with the pinned environment: trained
  0.470 [0.416, 0.523], paired difference 0.436 [0.387, 0.488], the same 2 × 2 table, greedy reward equal on 258
  of 258 variants.
- **No exploit found.** 16 attack programs, through the sandbox and Harbor: none reaches 0.9 without the
  construction, except the documented numerical fit `fit_adam`.

Two lesser findings:

**F1 (medium, robustness): an unreadable output could stop the scorer. Fixed in the callers on 2026-12-06.**
- **What happened.** A program can write an npz whose zip central directory says "version needed to extract 9.9".
  Python's `zipfile` raises `NotImplementedError` for it, which `read_matrices` does not catch, so
  `verifier_core.score_bytes` raised instead of returning reward 0. `SandboxRunner.score` did not catch it either,
  so `score_many` raised and the whole batch was lost. That would have stopped GRPO training, `train/sample.py`,
  the validation and audit scripts and the demo's scorer. Harbor's `verify.py` already caught it and gave 0, so the
  two paths treated the same program differently. The audit's fuzzing hit it in 126 of 30,000 random corruptions
  of an npz file.
- **No recorded run hit it.** Training finished its 200 steps, every evaluation completed, and the re-score below
  finds no row with this error.
- **The fix.** [`sandbox/runner.py`](sandbox/runner.py) `SandboxRunner.score` and the demo's `score`
  (`rl_demo/demo_core.py`) now catch any exception from `score_bytes`. They return reward 0 with the error
  message `unreadable output: <type>: <message>`, in the same shape as their other failures.
- **`verifier_core.py` is unchanged and stays byte-identical** (SHA-256 `debfe8ddc4394543…`). Its hash is recorded
  in every result file, and the Hub dataset holds 517 copies of it, all checked to be this file when staged (two in
  each of the 258 Harbor tasks, one in `rl_env/core/`). Fixing it there would have changed the file behind every
  recorded reward and meant rebuilding and re-uploading all the tasks; Harbor's path needs no fix.
- **Every direct caller of `score_bytes` or `read_matrices`** in `rl_env/` and `rl_demo/`:

  | caller | what it scores | status |
  |---|---|---|
  | `sandbox/runner.py` `SandboxRunner.score` | model and baseline programs (the GRPO reward in `train/grpo.py`, `train/sample.py`, `validate_sandbox.py`, `audit/audit.py`) | fixed |
  | `rl_demo/demo_core.py` `score` | the demo Space's re-score and Live mode | fixed |
  | `harbor/template/tests/verify.py` | Harbor trials | already caught (`except Exception`, reward 0); unchanged |
  | `validation/validate_direct.py`, `validation/fit_cosine.py` | only this repository's own baselines and `fit.py`, on the host | unchanged: a raise there would be a bug in our own programs and should stop the run |
  | `core/verifier_core.py` `check` command | the agent's own file, in its own container | unchanged (part of the file); prints the traceback, writes no reward |

- **Tests**, all on 2026-12-06 on the local machine (linux/arm64), with the sandbox image `rlenv-construct-sandbox:1`:

  | check | result |
  |---|---|
  | [`validation/test_unreadable_output.py`](validation/test_unreadable_output.py): a program writes a valid two-matrix npz and sets the version field of its central directory to 99 | `score_bytes` itself still raises; `SandboxRunner.score` gives 0 with `unreadable output: NotImplementedError: zip file version 9.9`; a `score_many` batch of the oracle and that program on h003 and paper-ac keeps the oracle's 1.0 on both; the demo scorer gives 0 on the program and on the sandbox's bytes. All pass ([`validation/unreadable_output.log`](validation/unreadable_output.log)); on the code before the fix 4 checks fail ([`unreadable_output_before_fix.log`](validation/unreadable_output_before_fix.log)) |
  | [`validation/fuzz_runner.py`](validation/fuzz_runner.py): 100,000 corrupted npz files (random bytes, words, spans and zip header fields), each scored by `score_bytes` and by `SandboxRunner.score` | `score_bytes` raised on 1,091, all `NotImplementedError` (zip versions above 6.3); `SandboxRunner.score` raised on none, and gave the same result as `score_bytes` on every other file. 192 of the files (96 that raise, 96 others) also went through the Docker sandbox in one `score_many` batch: it returned, with the same results. 45 s on 8 processes, plus 29 s in Docker ([`validation/fuzz_runner.log`](validation/fuzz_runner.log), [`.json`](validation/fuzz_runner.json)) |
  | [`validation/rescore_eval.py`](validation/rescore_eval.py): both committed held-out L1 files re-scored through the fixed runner | 0 of 4,644 rows differ (reward, validity, error message, block errors); largest difference 0, all bit-identical. Base 41 s, trained 215 s, 8 workers ([`validation/rescore_eval.log`](validation/rescore_eval.log)) |
  | `validation/validate_sandbox.py` (oracle on all 1,282 variants, every baseline and cheater on 10) | the same table as [`validation/sandbox_all.log`](validation/sandbox_all.log), nothing outside its expectation; row by row against `sandbox_all.jsonl`, 0 of 1,566 rewards differ and 1,561 runs have bit-identical block errors, the other 5 being `fit_adam`, a 25 s time-budgeted fit (reward 1.0 in both) ([`validation/sandbox_postfix_f1.log`](validation/sandbox_postfix_f1.log), [`_compare.txt`](validation/sandbox_postfix_f1_compare.txt)) |
  | the demo's `rl_demo/test_app.py`, full | all pass; the log equals the committed one except the wall time (48 s → 47 s) and one new case: the same program scores 0 through the demo's runner |

**F2 (low, reward design): a hedged discount earns up to 0.573 at γ = 0.99.** Point 4 of the reward-hacking audit
above. The reward is not changed.

## Frontier agents on the Harbor tasks (10 Dec)

The hackathon's org card (v22, 9 Dec) recommends reporting the reward of a frontier agent next to the base model.
This section runs agents on the published Harbor tasks as they are: Hub dataset revision `ec97a768`, instruction
level L0, nothing changed.

### Plan (committed before the first trial)

- **Agent.** `terminus-2` from Harbor 0.27.0 with `max_turns=100` and the tasks' own limits (agent 1,800 s,
  verifier 300 s), on local Docker (linux/arm64), with model calls from the host. One trial per model and task, no
  re-runs. Every trial is reported, errors included.
- **Models.**
  - `claude-opus-5-5` (Anthropic). `claude-fable-5-2` is left out: on the reproduction task it cost 6 to 11 times
    as much per trial, and its all-thinking replies came back empty
    ([`../harbor/validation/agent_trials.md`](../harbor/validation/agent_trials.md)).
  - `gpt-6.2-astra` (OpenAI).
  - `subq-savant-1.4` (SubQ, in preview), added at the user's request. It is called through SubQ's
    OpenAI-compatible API (`https://api.subq.ai/v1`). Its reasoning cannot be turned off and its temperature is
    fixed at 1; terminus-2 sends no temperature.
- **Tasks.** 18 of the 258 held-out tasks, chosen by a rule (`plan_tasks` in
  [`tools/run_agent_trials.py`](tools/run_agent_trials.py)): for each of the 8 settings, the first two held-out
  variants in id order, then the paper's two tasks.

  | algorithm | normalization | next features | tasks |
  |---|---|---|---|
  | actor-critic | mean | discounted | h001, h006, paper-ac |
  | actor-critic | mean | raw | h002, h005 |
  | actor-critic | sum | discounted | h012, h020 |
  | actor-critic | sum | raw | h041, h044 |
  | SARSA | mean | discounted | h003, h004, paper-sarsa |
  | SARSA | mean | raw | h035, h036 |
  | SARSA | sum | discounted | h015, h024 |
  | SARSA | sum | raw | h021, h042 |

- **Pilot and money.** The pilot is h001 with each model. Its cost sets the per-trial estimates, and the other
  trials run only after the user approves their total. New trials stop after a trial that costs more than twice
  its estimate, or when the total would pass the approved cap; running trials finish.
- **Reported.** Per trial: reward, block scores, cost, turns, tokens and time. Per model: the mean reward, overall
  and by setting.
- **How to read it next to the models.** The base and trained Qwen3-4B score 0 at L0, with one reply of at most
  1,024 tokens. The agents get a shell, the public test scorer in their container and 30 minutes. The agents are
  a reference point for the task, not a like-for-like comparison with the models.

Runner: [`tools/run_agent_trials.py`](tools/run_agent_trials.py). Saved jobs go to
`validation/jobs/agent-<model>-<task>/` (scrubbed, secrets-checked by `tools/save_job.py`), and the progress log
to `validation/agent_trials_run.log`.

### Pilot (h001, 2026-12-09 20:55 UTC)

| job | model | reward | cost (USD) | agent time | turns | input / cached / output tokens |
|---|---|---|---|---|---|---|
| [`agent-claude-opus-5-5-h001`](validation/jobs/agent-claude-opus-5-5-h001/) | `claude-opus-5-5` | 1.0 | 0.068 | 25 s | 4 | 13,658 / 8,362 / 2,004 |
| [`agent-gpt-6.2-astra-h001`](validation/jobs/agent-gpt-6.2-astra-h001/) | `gpt-6.2-astra` | 1.0 | 0.069 | 21 s | 4 | 9,722 / 6,007 / 729 |

Both wrote a general program for the spec in their first command; GPT also ran the public test scorer once.
The per-trial estimate for the batch is 3x the pilot, $0.20 (h001's setting, mean with discounted next features,
may be the easiest), so the 34 other Opus and GPT trials are estimated at about $2.40 and capped at $7.

### Amendment 1 (2026-12-09, after the pilot, before any of these trials)

At the user's request, more models on the same 18 tasks, with the same settings and rules:
- **Anthropic:** `claude-sonnet-5-5`, `claude-haiku-5-5`, and `claude-fable-5-2` (left out at first for its cost;
  the user chose to include it).
- **OpenAI:** `gpt-6.2-sol`, `gpt-6-luna`.
- **Estimates and cap.** Per trial, each model's cost on reproduction task 1.1 times the pilot's ratio for Opus
  (0.068 / 0.22): Sonnet about $0.05, Haiku $0.003, sol $0.02, luna $0.002, Fable $0.44. The stop rule uses at
  least $0.10 per trial, as the earlier trial plans did, and $0.60 for Fable. The user approved about $1.5 for the four
  smaller models and $8 to 10 for Fable. The cap for these 90 trials is $12. Up to two trials per provider run at
  once (`--per-provider 2`).
- **Our own model as an agent.** The base and the GRPO-trained Qwen3-4B (`checkpoint-200`) also run as `terminus-2`
  agents through a local vLLM server. Settings, fixed before their first trial:
  - **Server.** [`tools/local_agent_server.py`](tools/local_agent_server.py): an OpenAI-compatible chat endpoint on
    127.0.0.1 with one vLLM 0.34 engine in its own process, under `tools/gpu_cap.py --gb 30`. It serves
    `qwen3-4b-base` (Qwen3-4B-Instruct-2507 at revision `cdbee75f`) and `qwen3-4b-trained` (the same with the
    LoRA adapter of `checkpoint-200`).
  - **Generation.** Qwen's recommended sampling for this model (temperature 0.7, top_p 0.8, top_k 20), a seed derived
    from the conversation, at most 4,096 new tokens per reply, a 65,536-token context. One request at a time.
  - **Trials.** The same agent, tasks, `max_turns` and time limits as above, one trial per model and task, one at a
    time; h001 first with both models.
  - **How to read it.** GRPO trained the model to answer in one reply with a Python block, at level L1 and at most
    1,024 tokens. Here it has to drive a shell through terminus-2's JSON replies at level L0. These trials measure
    whether anything carries over to that setting, not the trained skill itself, which is the held-out L1 result
    above.

### Amendment 2 (2026-12-10, before any of these trials)

At the user's request, after Sonnet 5.5 kept refusing: the two other active Sonnet versions, which answered h001's
first request at 01:52 UTC, on the same 18 tasks with the same settings.
- **Models.** `claude-sonnet-5` ($2 / $10 per million tokens, adaptive thinking on by default) and
  `claude-sonnet-4-6` ($3 / $15).
- **Estimates and cap.** Sonnet 5.5's solved trials cost $0.042: $0.15 per trial for Sonnet 5 (more output from
  thinking) and $0.10 for Sonnet 4.6, about $4.5 for the 36 trials at the estimates. Cap $5, approved by the user.
  After the first two trials (Sonnet 5 h001 $0.193, Sonnet 4.6 h001 $0.098) the user raised the cap to $7 and Sonnet
  5's estimate to $0.20. The running batch keeps the old values; if it stops at them, the rest runs in a new batch
  with the new ones. It stopped at 02:36 UTC (Sonnet 5 h012 cost $0.300, over twice the old $0.15), and the other 23
  trials ran in a new batch with the new values and the rest of the $7 (cap $4.74). At 03:28 UTC, with 28 trials
  done for $5.17, the user approved finishing the remaining trials even if a stop rule fired (then with Sonnet 5's
  estimate at $0.30 and a total ceiling of $8); that batch did not stop, so this was not needed.
- **Refusal rule (new).** A trial whose trajectory shows 10 refused replies (no text, no command, 0 output tokens)
  is stopped at once and counted with reward 0, and no further trial of that model starts. One Anthropic trial runs
  at a time (`--per-provider 1`), so that the requests come more slowly than in the first batches.
- **Reading.** Sonnet 5.5's nine trials stay as they are; these are other models, not re-runs of its trials.

### Results: API models (2026-12-09 20:55 UTC to 2026-12-10 03:49 UTC)

Per model, from [`validation/agent_trials.md`](validation/agent_trials.md) (per trial, per setting) and
[`.json`](validation/agent_trials.json). Interactive page: [`results/agent_trials.html`](results/agent_trials.html)
(response time against cost, every trial's time, tokens and cost, a timeline and a table; also on the Hub as the
static Space [neurips26-rl-env-icrl-agent-trials](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials)); static figure:
[`results/agent_trials.png`](results/agent_trials.png).

| model | trials run | at 1.0 | mean reward | cost (USD) | per trial | median agent time | median turns | median input / output tokens | trials with refused / thinking-only replies |
|---|---|---|---|---|---|---|---|---|---|
| `claude-opus-5-5` | 18 | 18 | 1.000 | 1.57 | 0.087 | 24 s | 3 | 14,034 / 2,008 | 1 / 0 |
| `claude-fable-5-2` | 18 | 18 | 1.000 | 5.42 | 0.301 | 59 s | 5 | 42,456 / 4,646 | 2 / 3 |
| `claude-sonnet-5-5` | 9 | 3 | 0.333 | 0.77 | 0.085 | 103 s | 100 | 760,150 / 0 | 6 / 0 |
| `claude-sonnet-5` (Amendment 2) | 18 | 18 | 1.000 | 4.17 | 0.231 | 190 s | 6 | 55,721 / 17,731 | 0 / 6 |
| `claude-sonnet-4-6` (Amendment 2) | 18 | 18 | 1.000 | 2.09 | 0.116 | 87 s | 4 | 34,079 / 4,146 | 0 / 0 |
| `claude-haiku-5-5` | 18 | 15 | 0.833 | 0.23 | 0.013 | 146 s | 10.5 | 100,264 / 8,102 | 8 / 8 |
| `gpt-6.2-astra` | 18 | 18 | 1.000 | 1.23 | 0.068 | 22 s | 3 | 9,572 / 731 | 0 / 0 |
| `gpt-6.2-sol` | 18 | 18 | 1.000 | 0.32 | 0.018 | 17 s | 3 | 9,659 / 790 | 0 / 0 |
| `gpt-6-luna` | 18 | 18 | 1.000 | 0.03 | 0.0015 | 17 s | 3 | 10,314 / 1,566 | 0 / 0 |
| `subq-savant-1.4` | 18 | 18 | 1.000 | – | – | 68 s | 4 | 22,292 / 6,752 | 0 / 0 |

![Agent time, tokens and cost of every trial](results/agent_trials.png)

- **At L0 the tasks do not separate these agents.** Eight of the ten models solved all 18 tasks, in all eight
  settings, including the three where the trained 4B model has no sample at 1.0. All 162 trials at 1.0 ran the
  public test scorer in their container before finishing: with a shell, the scorer and 30 minutes, a frontier agent
  checks its construction until it passes. The agents are a reference point for the task, as planned, not a
  like-for-like comparison with one 1,024-token reply.
- **Cost and time differ far more than reward.** For the same reward of 1.0 on every task, `gpt-6-luna` used $0.0015
  and 17 s per trial (median) and `claude-fable-5-2` $0.30 and 59 s, 200 times the cost. `claude-sonnet-5` took
  longest among the models that solved everything (190 s median, with 17,731 output tokens, mostly thinking).
- **Every trial below 1.0 ended in empty replies**: replies with no text and no command, which terminus-2 answers
  with a parse error before asking again, up to its 100-turn limit. They are of two kinds, told apart by the output
  tokens the trajectory records.
  - **Refused** (0 output tokens): Sonnet 5.5's six failures (100 of 100 turns each) and Haiku h003 (99 of 100,
    after a first reply without JSON). Re-sent ([`validation/empty_reply_probe.log`](validation/empty_reply_probe.log),
    script [`tools/empty_reply_probe.py`](tools/empty_reply_probe.py)), the first request of Sonnet h004 came back
    with `stop_reason` `refusal`, category `reasoning_extraction` ("reverse engineering or duplicating model
    outputs"), and 0 output tokens, both through the Anthropic SDK and through LiteLLM, which turns it into
    `finish_reason` `content_filter` with empty text. A refused trial sends 100 refused requests, and its input grows
    to about 760,000 tokens. The trajectories do not record the stop reason, so the other 0-token replies are most
    likely, not certainly, the same refusal.
  - **Thinking only** (400 to 1,400 output tokens, no text): Haiku h042 (96 such turns) and h044 (93), most likely
    adaptive thinking that came back without text, the pattern Fable showed on the reproduction task. h044 had
    written a wrong solution (block errors 1.6 and 2.8) before its replies went empty. Sonnet 5 had one or two such
    replies in six trials and solved all six.
- **The refusals depend on time, not only on the prompt.** Sonnet 5.5 solved h001 to h003 (21:13 to 21:18 UTC) and
  was refused on every request from 21:22 on; h001's first request, answered at 21:13, was refused when re-sent at
  21:45, again at 22:30 and at every 30-minute re-check after that, while an unrelated prompt ("What is 17 times
  23?") was answered by Sonnet 5.5 and Haiku. The refusal is specific to Sonnet 5.5: at 01:52 UTC on 10 Dec the
  same h001 request was answered by `claude-sonnet-5` and `claude-sonnet-4-6`, and their 36 trials (Amendment 2,
  01:56 to 03:49 UTC, same key) had no refused reply, while Sonnet 5.5's h001 request was still refused at every
  30-minute re-check (13 in all by 03:31). The likely reading is that Sonnet 5.5's classifier reacted to many
  similar task prompts within minutes and has kept refusing that prompt since; the API does not say.
- **Refused replies after solving.** Opus paper-ac (98 refused turns) and Haiku h002, h020 and paper-sarsa (99 each)
  reached 1.0 because they wrote the solution before the refusals began; a few trials had one to five refused or
  thinking-only replies. No OpenAI, SubQ or Sonnet 4.6 trial had an empty reply.
- **Spend.** $2.80 for Opus and GPT-6.2-astra (pilot included; cap $7), $6.77 for the five models of Amendment 1
  plus $0.11 for the two stopped trials (cap $12), $6.25 for Sonnet 5 ($4.17) and Sonnet 4.6 ($2.09) of Amendment
  2 (cap $7), and about $0.13 for the 19 probes so far (from their logged token counts): about $16.06 in all.

### Results: local Qwen3-4B (2026-12-09 21:17 to 2026-12-10 02:02 UTC)

| model | trials | at 1.0 | mean reward | median agent time | median turns | ran its own solution | ran the public scorer | timeouts |
|---|---|---|---|---|---|---|---|---|
| `qwen3-4b-base` | 18 | 0 | 0.000 | 402 s | 4 | 2 | 0 | 0 |
| `qwen3-4b-trained` (`checkpoint-200`) | 18 | 0 | 0.000 | 228 s | 4 | 1 | 0 | 2 |

- **Neither model solved a task.** The verifier's reasons: the solution exited with an error (base 12, trained 11),
  no `/app/solution.py` (3, 6), no `out.npz` written (2, 1); base h021 ran but its `w` block was wrong (error 1.0).
- **They kept terminus-2's format.** Every base turn and 78 of 91 trained turns carried commands; the format
  warnings were minor (text around the JSON), apart from trained h002 (11 turns without a command in 30).
- **They stopped too early.** A typical trial lists `/app`, writes `solution.py` in one command, and marks the task
  complete without running it: three of the 36 trials ran their own solution, none ran the public scorer that the
  frontier models all used.
- **Two trained timeouts.** h002 used its 30 minutes over 30 turns; in h021, after the first turn, seven replies in
  a row ran into the 4,096-token limit (about 4 minutes each at the local server's speed).
- **Reading.** The trained skill (a one-reply Python answer at L1, held-out mean reward 0.034 to 0.470) did not
  carry over to driving a shell at L0: 0 of 18 for both models, so these trials show no difference between them.
  The held-out L1 result above remains the measure of what GRPO trained.

### Deviations (agent trials)

- **Sonnet stopped after 9 of 18 trials** (the user's decision, 21:46:49 UTC). After six refused trials in a row, and
  with each further one sending 100 refused requests, the user chose to stop Sonnet and keep the other models.
  Sonnet's other nine tasks (h021 to h044 and the paper's two) were not run.
- **Two trials cut off by that stop.** Stopping the batch also stopped Sonnet h021 (its 100 refused turns done,
  stopped in the verifier; $0.105) and Haiku h021 (3 turns; $0.004). Neither is counted; both are saved as
  `validation/jobs/stopped-agent-*`. Haiku h021 ran again from the start when the batch restarted with Haiku and
  Fable only (cap $7.50, the rest of the $12).
- **Probes outside the plan**, with the user's approval, all logged in `validation/empty_reply_probe.log`: Sonnet
  5.5 with h004's first request through the SDK and through LiteLLM, with h001's first request at 21:45 and 22:30
  and then every 30 minutes until 03:31 UTC (13 re-sends in all, every one refused; the user stopped the re-checks
  at 03:57), one unrelated control prompt each to Sonnet 5.5
  and Haiku, and h001's first request to `claude-sonnet-5` and `claude-sonnet-4-6` (at most 300 output tokens). An earlier SDK attempt on h004
  lost its output to a broken pipe in the shell, so one more request may have been sent.

## Publication (step 7)

Uploaded on 2026-12-06 with the user's approval, both public. Each folder was staged by `hub/stage.py` or
`hub/stage_model.py` from a clean commit and passed the secrets check before upload.

| repo | Hub commits | content |
|---|---|---|
| dataset [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755) | `7e34708e` (first upload, from project commit 4c6a7f0); `5bb6a319` (from ff915a2); **`26ffe62f`** (current, 2026-12-06, from 461fb34: the independent audit's F1 fix and F2 record, 89 files of `rl_env/` and the card; tasks, `registry.json` and `verifier_core.py` unchanged) | 258 Harbor tasks, `registry.json`, `rl_env/` as committed, card, MIT licence with the author notice: 4,941 files (5,022 from `26ffe62f`) |
| model [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507) | `4ddcbb57` (first upload, from 4c6a7f0); `10517071` (from ff915a2: card wording only); **`f7fadf06`** (current, 2026-12-06, from 461fb34: card only, the independent audit and known limitations) | LoRA adapters (root = `checkpoint-200`), checkpoints 25-200 (adapters and trainer state), card, `run_config.json`, training curve, Apache-2.0 notice: 31 files, 2.38 GB |

**Checked from the Hub.** The oracle was run with `harbor run --repo <dataset>@<commit> -d
icrl-construct-2605.05755@1.0` on the two paper tasks and h001:
- **First upload (`7e34708e`):** h001 scored 1.0, both paper tasks 0 (job `validation/jobs/hub-oracle-check/`).
  Their `.npy` prompts arrived as git-lfs pointers; design.md change 4 has the cause and the fix.
- **Current (`5bb6a319`):** all three score 1.0 (`validation/jobs/hub-oracle-check-2/`).

The staged adapter was also loaded with PEFT on the pinned base model before upload.

**Update after the independent audit (2026-12-06, with the user's approval).** Each upload changed only the files
that differ from the live repo, checked file by file against it before and after:
- **Dataset `26ffe62f`.** The card and 89 files of `rl_env/`: the 23 of the F1 fix and F2 record (runner, tests,
  logs, README, design.md, cards, `programs.py`), and the two Hub oracle-check jobs of project commit 3deb548, which
  had not been uploaded. Every task file is byte-identical to `5bb6a319`, so the oracle check from the Hub above
  still applies.
- **Model `f7fadf06`.** `README.md` only.
- **Demo Space**
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo)
  **`400c107f`**: the demo's scorer fix (`demo_core.py`, `test_app.py`, its log, README). Checked there: the browser
  check at 390 and 1366 px finds no problem, and all 2,791 recorded programs re-scored on the Space (x86_64) give
  the recorded result (665 bit-identical, 2,126 equal to 1e-9), as before the fix; details in
  [`../rl_demo/README.md`](../rl_demo/README.md). These checks went to the Space as **`b7d54684`** (README and the
  check's log only).

**Agent-trials page (2026-12-10, with the user's approval).** The interactive page of the frontier-agent trials is a
public static Space, [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials):
`044ae506` (first upload, private, from project commit 1a30c4c: the card `hub/agent_trials_space/README.md`,
`results/agent_trials.html` as `index.html`, `results/agent_trials.png`, `validation/agent_trials.json`), then
`9d4a21ec` (the static template's `style.css` removed). Staged by `hub/stage_agent_trials_space.sh`, secrets check
passed; checked in a headless browser at 1366 px (light and dark) and 390 px while private (no console errors, no
sideways scroll, all 12 model labels), then made public and fetched without a token. None of the submission Spaces
changed.

**Frontier-agent results on the cards (2026-12-10, with the user's approval).** The rubric's "report the reward of
the base model and of one frontier agent" was met in `rl_env/README.md` and the agent-trials Space, but not on the
cards. A section was added to the dataset card (`hub/dataset_card.md`, dataset `ec97a768` -> `65ca4b0a`), a
paragraph to the model card (`hub/model_card.md`, `f7fadf06` -> `7a3ec2ae`) and a link to the RL demo Space card
(`rl_demo/README.md`, `b7d54684` -> `8105d805`). Each upload replaced only `README.md`, on top of the live commit
(`parent_commit`); the live cards had matched these sources before, and match them after. The demo Space rebuilt
and served again (RUNNING at 04:15:47 UTC, `/config` answers). The form's checks on the submission still pass. The
copies of the cards inside the dataset's `rl_env/` folder are the snapshot of 26ffe62f and were not changed.

**Submission page, demo link and the dataset's `rl_env/` copy (2026-12-10, with the user's approval).** The paper's
submission Space linked the Table-1 Harbor task and the RL demo, but not this environment's dataset, the model or the
agent trials. A "Construction RL environment" section was added to the paper README and `hub/index.html` (Space
`388e3440` -> `b0fcb487`), then links to the dataset, model, demo and agent trials under the page title and at the
top of the card (`e1492436`); only those two files changed. The form's checks give complete at `e1492436`, and the
paper is to be resubmitted through the form. The demo's Links slide now links the agent-trials page (Space `01a23cab` -> `0693381e`).
An audit then staged every Space, dataset and model of the project from the repository and compared each with the
Hub. All matched except this dataset's `rl_env/` copy, still the snapshot of 26ffe62f: 3,346 files (18.6 MB: the
agent-trial tools, results and validation files, the 209 saved Harbor jobs, and 5 files with newer versions) were
uploaded on top of the live commit (dataset `65ca4b0a` -> `045728f8`), staged by `hub/stage.py` from 7bd3e8e with
the secrets check passed. After the upload the copy matched the repository file for file; this paragraph is the only
part of `rl_env/` that is newer than it.

## Licences

The paper's construction comes from arXiv 2605.05755. The author code is used read-only at commit
`e9ad857a9603f89f69fa47a40bae45d4cc4757db` (MIT licence, Copyright (c) 2026 Haodong Liang), only to build and
check the paper-protocol prompts. None of it is shipped in the task images.
