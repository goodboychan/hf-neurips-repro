---
title: "Agents on the construction tasks (arXiv 2605.05755)"
sdk: static
emoji: "📈"
colorFrom: blue
colorTo: gray
short_description: "12 agents on 18 Harbor tasks: reward, time, tokens, cost"
license: mit
datasets:
- Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755
models:
- Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507
tags:
- neurips2026-repro
- paper-2605.05755
- rl-environment
- agents
---

# Agents on the construction tasks (arXiv 2605.05755)

[Paper](https://arxiv.org/abs/2605.05755) ·
[Environment (Hub dataset)](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755) ·
[Trained model (LoRA adapter)](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507) ·
[Plan, amendments, raw jobs and scripts (GitHub, commit 1a30c4c)](https://github.com/goodboychan/hf-neurips-repro/tree/1a30c4c/papers/2605.05755-icrl-transformer-theory/rl_env#frontier-agents-on-the-harbor-tasks-10-dec)

The construction environment for arXiv 2605.05755 publishes Harbor tasks: write the weight matrices with which one
linear-attention layer carries out one reinforcement-learning update, checked block by block by a verifier. This page
shows what agents do with these tasks. Twelve models ran Harbor 0.27.0's `terminus-2` agent on 18 held-out tasks at
instruction level L0 (two per setting of algorithm, normalization and next features, plus the paper's two tasks):
one trial per model and task, at most 100 turns and 30 minutes, with a shell and the public test scorer in the
container. The plan was committed before the first trial; two amendments, each committed before its trials, added
models.

The page (`index.html`) plots each model's median agent time against its mean cost per trial, every trial's time,
input and output tokens and cost, a timeline of the runs, and tables per model and per trial. It is self-contained
and makes no network requests.

## Results

| model | trials | at reward 1.0 | cost (USD) | per trial | median agent time | median turns |
|---|---|---|---|---|---|---|
| `claude-opus-5-5` | 18 | 18 | 1.57 | 0.087 | 24 s | 3 |
| `claude-fable-5-2` | 18 | 18 | 5.42 | 0.301 | 59 s | 5 |
| `claude-sonnet-5-5` | 9 | 3 | 0.77 | 0.085 | 103 s | 100 |
| `claude-sonnet-5` | 18 | 18 | 4.17 | 0.231 | 190 s | 6 |
| `claude-sonnet-4-6` | 18 | 18 | 2.09 | 0.116 | 87 s | 4 |
| `claude-haiku-5-5` | 18 | 15 | 0.23 | 0.013 | 146 s | 10.5 |
| `gpt-6.2-astra` | 18 | 18 | 1.23 | 0.068 | 22 s | 3 |
| `gpt-6.2-sol` | 18 | 18 | 0.32 | 0.018 | 17 s | 3 |
| `gpt-6-luna` | 18 | 18 | 0.03 | 0.0015 | 17 s | 3 |
| `subq-savant-1.4` | 18 | 18 | – (free preview) | – | 68 s | 4 |
| `qwen3-4b-base` (local) | 18 | 0 | – (local GPU) | – | 402 s | 4 |
| `qwen3-4b-trained` (local, GRPO) | 18 | 0 | – (local GPU) | – | 228 s | 4 |

![Agent time, tokens and cost of every trial](agent_trials.png)

- **At L0 these tasks do not separate frontier agents.** Eight of the ten API models solved all 18 tasks. All 162
  API trials at 1.0 ran the public test scorer before finishing: with a shell, the scorer and 30 minutes, an agent
  checks its construction until it passes.
- **Cost and time differ far more than reward.** For the same reward of 1.0 on every task, `gpt-6-luna` used
  $0.0015 and 17 s per trial and `claude-fable-5-2` $0.30 and 59 s.
- **Every API trial below 1.0 ended in empty replies** (no text and no command). Seven were refusals by the API
  (0 output tokens): Sonnet 5.5's six failures and Haiku h003. Re-sent, such a request came back with stop reason
  `refusal`, category `reasoning_extraction`. Two were thinking-only replies (output tokens, no text): Haiku h042 and
  h044. Sonnet 5.5 was refused on every request from 21:22 UTC on 9 Dec and was stopped after 9 trials (the user's
  decision); Sonnet 5 and Sonnet 4.6, run later from the same key, had no refused reply.
- **The local Qwen3-4B, base and GRPO-trained, solved none.** They kept terminus-2's reply format but wrote
  `solution.py` and marked the task complete without running it. What GRPO trained (one Python reply at level L1,
  held-out mean reward 0.034 to 0.470) did not carry over to driving a shell at L0.

## How to read it

- One trial per model and task, so there are no seeds and no error bars; a model's 18 trials span the 8 settings.
- Cost is Harbor's `cost_usd`, computed by LiteLLM from list prices at run time. SubQ's preview was free; the local
  models ran on a local GPU through an OpenAI-compatible vLLM server.
- The agents are a reference point for the tasks, not a like-for-like comparison with the trained model's own
  setting (one reply of at most 1,024 tokens, no shell, no scorer).
- The plan, both amendments, the deviations (Sonnet 5.5 stopped, two trials cut off by that stop, the refusal
  probes) and every saved job (trajectory, verifier output, scrubbed and secrets-checked) are in the GitHub folder
  linked above.

## Files

- `index.html`: the interactive page.
- `agent_trials.json`: one record per trial (207): model, task and setting, reward, block errors, cost, tokens,
  agent and trial time, turns, empty and refused replies, public scorer runs.
- `agent_trials.png`: the static figure above.
