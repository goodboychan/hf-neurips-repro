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

<!-- TO FILL after evaluation: results (held-out base vs trained with CIs, breakdowns, L0, calibration, Harbor
check), what it learned, the audit, training run (curve, times, run conditions). Include the diagnostics added after
step 74 (entropy, share of groups with reward spread; marked as not pre-registered) and whether the held-out greedy
and sampled means end up close (the expected sign of the same collapse). -->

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
