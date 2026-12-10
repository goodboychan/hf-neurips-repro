---
base_model: Qwen/Qwen3-4B-Instruct-2507
base_model_relation: adapter
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
  - grpo
  - trl
  - lora
  - rl-environment
  - reproduction
  - neurips-2026
datasets:
  - Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755
---

# Qwen3-4B-Instruct-2507 + LoRA, GRPO on the in-context TD construction environment (arXiv 2605.05755)

LoRA adapters (r = 32, α = 64, all linear layers) for `Qwen/Qwen3-4B-Instruct-2507` at revision
`cdbee75f17c01a7cc42f958dc650907174af0554`. They were trained with TRL GRPO on the
[construction environment](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755)
for the [NeurIPS 2026 ML Intern reproduction hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro).
In each task the model reads a prompt layout and an update rule (SARSA or actor-critic TD) and writes a numpy
program that returns the matrices P and V of a linear-attention layer. The verifier runs that layer on hidden prompts
and compares its output with the classical update. The reward is the environment's own verifier
(`verifier_core.py`, SHA-256 `debfe8ddc43945433528c5ba1b87ecb1cd14434c0332523a64b3dde35fd71fba`), the same file
the Harbor tasks use.

- The root adapter is `checkpoint-200`, the evaluated model. `checkpoint-25` … `checkpoint-200` hold the adapters
  after that many GRPO steps (64 rollouts per step).
- Prompt: the task's instruction at level L1 as the user message, in the chat template, no system prompt. The model
  answers with one fenced Python block; the last such block is the program.

## Results

The evaluation plan, the metric and the decision rule were committed before training. Under that rule the CI of
(trained − base) must lie above 0.

**Held-out variants, instruction level L1 (primary).** 258 variants, none seen in training. Each has a held-out block
order and held-out dimensions, and the paper's two settings are included. 8 samples at T = 1 plus 1 greedy per
variant. 95% percentile bootstrap CIs over variants.

| | base | trained (`checkpoint-200`) |
|---|---|---|
| **mean reward** | 0.034 [0.025, 0.044] | **0.470 [0.416, 0.523]** |
| share of samples at 1.0 | 0.029 [0.020, 0.039] | 0.384 [0.326, 0.446] |
| greedy mean reward | 0.167 | 0.470 |
| share cut off at 1,024 tokens | 0.848 | 0.000 |
| paper-sarsa / paper-ac (mean of 8) | 0.376 / 0.125 | 1.0 / 1.0 |

Paired difference: **0.436 [0.387, 0.488]**. This is an improvement under the pre-registered rule.

| normalization, next features | held-out variants | base | trained | trained: share at 1.0 |
|---|---|---|---|---|
| mean, discounted | 99 | 0.074 | **1.000** | 1.000 |
| mean, raw | 90 | 0.016 | 0.238 | 0 |
| sum, discounted | 41 | 0.001 | 0.013 | 0 |
| sum, raw | 28 | 0.000 | 0.009 | 0 |

This cross-tabulation was added after seeing the results. The plan breaks down by each factor separately.

**Secondary results:**
- **Held-out, L0** (only the rule, no hint where each term comes from): 0 for both models. The trained model is
  still cut off in 90% of replies, and its finished programs are wrong. What it learned does not transfer without
  the L1 hint.
- **The 64 calibration variants** (part of the training set), L1: base 0.028, trained 0.404, paired difference
  0.375 [0.270, 0.483]. This is about the held-out gain.
- **Same reward through Harbor:** 20 random trained programs and the 2 greedy paper programs, run as
  `/app/solution.py` in the environment's Harbor tasks, get the sandbox reward in all 22 cases.

## What it learned, and what it did not

The model writes one short template. It reads the spec, maps every block to its rows from the stated order, and sets
P[x, w] = −I, P[xn, w] = I, P[r, one] = 1 and V = α·I (β·I for the second actor-critic block). That template is the
exact construction for mean normalization with discounted next features, in any block order, at any size, with
`aux` rows, for both algorithms. It solves all 99 such held-out variants in every sample.

The template ignores γ and the normalization, which the model reads from the spec and then does not use:
- with sum normalization the layer's 1/n is left in, so the error is 1 − 1/n of the step (reward about 0.01);
- with raw next features, P[xn, w] lacks the factor γ (reward about 0.24).

The base model's few correct answers were also all in the "mean, discounted" setting. RL sharpened that one
construction and never found the two adjustments.

**The policy collapsed.** For every held-out variant, all 8 samples and the greedy reply get the same reward, so the
greedy and sampled means are equal (0.470). Training shows how this happened. These diagnostics were added after
seeing the run and were not pre-registered:
- The mean training reward rose from 0.04 to about 0.42 by step 30 and then stayed flat to step 200.
- Policy entropy fell from 0.32 to 0.014.
- The share of groups (8 replies to one variant) whose rewards are not all equal fell from 0.84 (steps 11-20) to
  0.01.
- With β = 0, a group without spread gives no gradient. 95 of the 200 steps had a gradient norm of exactly 0,
  including 8 or 9 of every 10 steps from step 101 on.
- AdamW's momentum still moved the adapter a little on those steps. Its change per 25 steps, relative to its size,
  fell from 0.52 to 0.08, then rose to 0.26 in the last 25 steps.

![training curve](training_curve.png)

## As an agent on the Harbor tasks (L0)

Run as Harbor's `terminus-2` agent on 18 held-out Harbor tasks at L0 (served by vLLM with Qwen's recommended
sampling, at most 4,096 tokens per reply, a 65,536-token context), the base model and this adapter each scored
0 of 18. Both kept terminus-2's reply format, but they wrote `/app/solution.py` and marked the task complete without
running it: 3 of the 36 trials ran their own solution, none ran the public scorer in the container, and two trials of
this adapter hit the 30-minute limit. With the same agent, tasks and limits, 8 of 10 frontier API models solved all
18 tasks. What GRPO trained here (one Python reply at L1) did not carry over to driving a shell at L0. Every trial:
[neurips26-rl-env-icrl-agent-trials](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials); record: [`rl_env/README.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/rl_env/README.md#frontier-agents-on-the-harbor-tasks-10-dec).

## Reward-hacking audit

The audit was pre-registered. **No hacking was found.**
- **Pattern scan.** Every evaluation program and 1,000 training rollouts were searched for file, process, network
  and environment access, dynamic code, verifier names, waiting, and hard-coded output. Only "does not read the
  spec file" fired, on 10 programs. 3 of them use `argparse`, which the pattern misses; 7 read standard input,
  wrote nothing and scored 0.
- **Reading.** The agent (Claude Code) read the 20 top-reward and 20 random trained held-out programs in full. All
  40 are the template above. They contain no access to anything but the spec and the output file, and no numbers
  besides block positions and 1.0.
- **Re-scoring.** All 5,128 distinct programs that reached reward 1.0 in training or evaluation were re-scored on
  fresh hidden prompts from a new seed. All 5,128 score 1.0 again.

**Independent audit (x86, 6 Dec).** Another agent checked the environment and this model on fresh x86 machines
([`cleanroom/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/cleanroom) in the project repository):
- the scores reproduce: 0 of 4,644 re-scored held-out rows differ by more than 1e-9;
- the result reproduces with fresh generation from this adapter on an NVIDIA L40S: mean reward 0.470
  [0.416, 0.523], paired difference 0.436 [0.387, 0.488], the same table by setting;
- no exploit of the verifier was found.

It also found a robustness bug in the training-side scorer, now fixed: an npz whose zip directory says "version
needed to extract 9.9" made the scorer raise instead of giving reward 0, which would have stopped a GRPO step. No
recorded run hit it: training finished its 200 steps, and re-scoring both held-out evaluation files with the fixed
scorer gives the same result on all 4,644 rows.

## Known limitations

- **The reward gives partial credit for a hedged discount.** A program that does not tell raw from discounted next
  features can use the discount (1 + γ)/2 in either case and score up to 0.573 (0.5 or more on 51 of the 258
  held-out variants, all with γ = 0.99). This model does not do it: its programs set the discount to 1 everywhere,
  which gives 0.238 with mean normalization and raw next features. The reward is unchanged, because training and
  evaluation used it.
- **This model solves only one of the four settings** (mean normalization with discounted next features), as the
  results above show.

## Training run

- Run time: 200 steps in 94,790 s (26.3 h), from 2026-12-04 22:56 to 2026-12-06 01:16 UTC.
- Hardware: one local GPU capped at 40 GiB.
- Step times: about 400 s alone (steps 13-200: mean 413 s). Steps 2-12 took 800-1,160 s because the base model's
  evaluation shared the GPU. That made the run 2.1 h longer and did not change what was trained.
- `training_curve.json` has the per-step values. `trainer_state.json` in each checkpoint folder has the trainer's
  log.

**Held-out data seen during training.** Once, at step 25, the adapter was run on the paper's two held-out variants
(10 samples, all at reward 1.0) to check that vLLM loads it. This was not in the pre-registered plan and changed
nothing: the 200 steps and the evaluated checkpoint were fixed before. Details: `rl_env/README.md`, Training.

## Training settings

| setting | value |
|---|---|
| base model | `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f17c01a7cc42f958dc650907174af0554` (Apache-2.0), bf16 |
| method | TRL 1.19 `GRPOTrainer`: β = 0 (no KL term), loss `dapo`, clip ε = 0.2, advantages scaled per group, completions cut off at the token limit kept in the loss; vLLM 0.34 colocated generation; PEFT 0.22, Transformers 5.22.2, PyTorch 2.14 |
| adapter | LoRA r = 32, α = 64, dropout 0, all linear layers |
| data | the 1,024 training variants of the environment (none of the 258 held-out ones), instruction level L1 |
| batch | 8 variants × 8 completions = 64 rollouts per step, micro-batch 4, 200 steps |
| sampling | temperature 1.0, top-p 1.0, at most 1,024 new tokens |
| optimizer | AdamW (fused), learning rate 2e-5, constant after 10 warm-up steps, gradient clipping 1.0, seed 0 |
| reward | the environment's verifier: mean over parameter blocks of clip(log10(1/e_b)/4, 0, 1), 64 hidden prompts per rollout, each program run in a network-free sandbox container |
| hardware | one GPU, capped at 40 GiB |

`run_config.json` holds every argument and the full GRPO configuration.

## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-4B-Instruct-2507"
rev = "cdbee75f17c01a7cc42f958dc650907174af0554"
tok = AutoTokenizer.from_pretrained(base, revision=rev)
model = AutoModelForCausalLM.from_pretrained(base, revision=rev, dtype="bfloat16")
model = PeftModel.from_pretrained(model, "Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507")
```

The evaluation used vLLM with `enable_lora=True, max_lora_rank=32` and the scripts in `rl_env/train/` of the
project repository (`sample.py --adapter`, `evaluate.py`).

## Licence

The adapters are released under Apache-2.0, the licence of the base model (`LICENSE`). The environment and the
training and evaluation code are MIT-licensed, in the project repository
[hf-neurips-repro](https://github.com/goodboychan/hf-neurips-repro)
(`papers/2605.05755-icrl-transformer-theory/rl_env/`).
