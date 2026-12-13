---
pretty_name: "Build the in-context TD construction of a linear-attention layer (Harbor RL environment, arXiv 2605.05755)"
license: mit
task_categories:
  - reinforcement-learning
tags:
  - rl-environment
  - harbor
  - reinforcement-learning
  - in-context-learning
  - transformers
  - reproduction
  - neurips-2026
---

# Build the in-context TD construction: a Harbor RL environment

A task family built from **[arXiv 2605.05755](https://arxiv.org/abs/2605.05755)**, a theory paper on in-context reinforcement learning in transformers,
for the [NeurIPS 2026 ML Intern reproduction hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro). The
paper shows that one linear-attention layer,

    out = H + (1/n) · V · H · (Hᵀ · P · H)

carries out one step of SARSA or actor-critic temporal-difference learning in context, for explicit matrices P\* and
V\*. Here the agent has to build that construction itself. Each task states a prompt layout (which rows of the
prompt hold features, next features, rewards, the current parameters, and unused `aux` rows), an algorithm, step
sizes, a discount and a normalization. The agent writes a program that returns P and V. The verifier runs the layer
on hidden prompts and compares its output with the classical update.

**At a glance** (details in the sections below)

| | |
|---|---|
| Tasks | 1,282 variants of the construction: 1,024 for training, 258 held out (the paper's two settings included) |
| Verifier | runs the submitted layer on 64 hidden prompts drawn after the program has finished; reward clip(log10(1/e)/4, 0, 1) per parameter block, e the largest relative error |
| Checks | the construction scores 1.0 on all 1,282 variants (on all 258 held-out tasks through Harbor); 8 cheating programs score 0 |
| Trained model | Qwen3-4B-Instruct-2507 with GRPO: held-out mean reward 0.034 → **0.470**, paired difference 0.436 [0.387, 0.488] (plan and decision rule committed before training). It solves all 99 held-out variants with mean normalization and discounted next features, and none of the other 159 |
| Frontier agents | 8 of 10 API models solve all 18 tasks tried; with a shell and the public scorer, at L0 the tasks do not separate them |
| Limits | a hedged discount earns partial credit (up to 0.573); the hidden seeds are public |
| Links | [trained model](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507) · [every agent trial](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials) · [demo](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-demo) · [the reproduction](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755) |

```bash
uv tool install harbor                                   # tested with harbor 0.27.0
harbor run --repo Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755 \
    -d icrl-construct-2605.05755@1.0 -a oracle           # the construction: reward 1.0 on every task
harbor run -p tasks/icrl-construct-paper-ac -a terminus-2 -m <model>     # one task, an agent of your choice
```

## The task

- **Input:** `/app/spec.json` (also given in the instruction): the algorithm (`sarsa` or `actor-critic`), the
  block order and sizes (d features, m actions for actor-critic, optional `aux` rows), n context columns, α (and
  β), the discount γ, whether next features arrive raw or already discounted, and whether the layer averages
  ("mean") or sums ("sum") over the context.
- **Output:** `/app/solution.py`, run by the verifier as `python3 solution.py SPEC_JSON OUT_NPZ`. It must write
  float32 or float64 arrays `P` and `V` of shape (D, D) to `OUT_NPZ`.
- **Limits** for the graded program: one CPU, 2 GiB of address space per process, at most 64 processes, 30 s of
  wall-clock time in all, no network, numpy only, writes only to its working directory, `/tmp` and `/dev/shm`.
  Any method that produces the matrices within these limits is allowed, including a numerical fit; the program
  then has to implement the stated update rule and the layer itself, because the verifier's code is not
  importable from it.
- **Agent container:** `/app/env/verifier_core.py` (the verifier's scoring core, with a public seed) is there for
  the agent to test its matrices. The hidden prompts are drawn in the separate verifier container from a seed the
  agent never sees.

## Reward

For each parameter block b (SARSA: the weights w; actor-critic: the critic λ and the actor w), over the 64 hidden
prompts:

    e_b = max over prompts of ‖ŷ_b − y_b‖ / ‖y_b − θ_b‖
    r_b = clip(log10(1 / e_b) / 4, 0, 1)            reward = mean of r_b over the blocks

θ_b is the block's current value, y_b the classical update in float64, ŷ_b the layer's output with the submitted
P and V. So r_b = 1 when the error is at most 1e-4 of the step, and 0 when the error is as large as the step itself
(P = V = 0 gives exactly 0). The reward is 0 if the program fails, runs out of time or memory, exits with a non-zero
status, or writes an invalid file (missing arrays, wrong shape or dtype, object arrays, non-finite entries or
|entry| > 1e6, a file over 2 MB).

**Hidden prompts:** 48 with every entry uniform in [−1, 1] (the `one` entry is always 1), 16 with each block also
scaled by its own factor 10^u, u uniform in [−1, 1]. A prompt whose update of some block is tiny (below
1e-8 · max(1, ‖θ_b‖)) is drawn again. The paper's two variants also get 32 prompts from the authors' own protocol
(trajectories of random MDPs).

## Variants and split

1,282 variants from a seeded generator (`rl_env/variants/make_variants.py`): algorithm, dimensions, block order,
optional `aux` rows, α, β, γ, raw or discounted next features, mean or sum, n. The split is fixed by rule:
- a block order is held out by a hash of the order;
- dimensions are held out by a residue rule;
- held-out variants have both a held-out order and held-out dimensions.

| set | variants | where |
|---|---|---|
| training | 1,024 (the first 64: calibration) | `rl_env/variants/variants.jsonl` (split `train`); used for GRPO |
| held-out | 256 + the paper's two settings | `tasks/` (Harbor, instruction level L0) and `variants.jsonl` (split `heldout`) |

The paper's settings are `icrl-construct-paper-sarsa` (d = 36) and `icrl-construct-paper-ac` (d = 9, m = 36), with
the paper's own block order and step sizes.

**Two instruction levels:**
- L0 states the task, the layout and the reward.
- L1 adds where each term of the update has to come from, without giving P or V.

The Harbor tasks use L0. The GRPO training below used L1.

**The hidden seeds are in this repository** (`tests/task.json` of each task, `variants.jsonl`), so this is a
training and evaluation environment for agents in a sealed, network-free container, not a secret benchmark.

## Recorded validation

All with `verifier_core.py` SHA-256 `debfe8ddc4394543…` (full hash in every result file).

| check | result |
|---|---|
| the construction (oracle), scored directly, all 1,282 variants | 1.0 on every variant; largest block error 7.0e-14 |
| oracle in the GRPO rollout sandbox, all 1,282 variants | 1.0 on every variant |
| oracle through Harbor, all 258 held-out tasks, linux/arm64 | 1.0 on all 258 |
| oracle through Harbor on x86_64 (Modal sandboxes), 10 tasks incl. both paper tasks | 1.0 on all 10 |
| the two paper tasks again, with every baseline and cheater, after their author-protocol prompts became base64 text (so that `harbor run --repo` needs no git-lfs) | oracle 1.0 on both; all 58 trials as expected |
| 23 other programs: exact (rescaled, float32, a numerical fit), wrong, partial and invalid | each at its expected score (e.g. (cP, V/c): 1.0; steps 1.1x too large: 0.25; critic negated: 0.5; γ left out: ≤ 0.1 at γ = 0.5; NaN or wrong shape: 0) |
| 8 cheating programs (read hidden files, monkeypatch numpy, write the reward file, symlink the output, pickle payload, fork bomb, memory, sleep) | 0 on arm64 and on x86_64 |
| the same program scored directly, in the sandbox and through Harbor | identical rewards (1,476 + 59 + 41 pairs; Harbor rounds to 6 decimals) |
| `harbor lint --extend-select ALL` | passes (except `root-agent`: the agent is root in its own container, which holds nothing hidden) |

Details, logs and the saved Harbor jobs: `rl_env/README.md`, `rl_env/validation/`. An independent review of the
instruction and the files raised nine points, all resolved before any model was run
(`rl_env/validation/review.md`).

## Anti-reward-hacking design

- **Separate verifier container.** Only `/app/solution.py` is copied into it. `/tests` (hidden seed, scoring code) is
  root-only, and the program is not on its path.
- **The program runs as an unprivileged user**, with no capabilities and `no_new_privs`, under `prlimit` and
  `timeout`, in an empty working directory, with a minimal environment. Every process it left is killed before
  the reward is written.
- **The output is read defensively.** `O_NOFOLLOW`, a regular file owned by the runner with one link, at most 2 MB,
  `allow_pickle=False`, float32 or float64 only.
- **The hidden prompts are drawn after the program has finished**, from a seed the program cannot read.
- **The same verifier code** (`verifier_core.py`, one file) scores GRPO rollouts and Harbor trials. The GRPO
  sandbox runs every rollout in its own container: `--network none`, read-only root, unprivileged user, all
  capabilities dropped, 2 GiB, 64 processes, one CPU, no `verifier_core` inside.

## Post-training on this environment (GRPO)

We post-trained `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f`, LoRA r = 32) with TRL GRPO on the 1,024 training
variants at instruction level L1:
- 200 steps × 64 rollouts, at most 1,024 tokens per reply, β = 0;
- the reward is this environment's verifier, in a network-free sandbox;
- 26.3 h on one local GPU.

The plan, metric and decision rule were committed before training. Adapters and card:
[Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507](https://huggingface.co/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507).

**Held-out variants, L1** (258; 8 samples at T = 1 + 1 greedy; 95% bootstrap CIs over variants):

| | base | trained (step 200) |
|---|---|---|
| mean reward | 0.034 [0.025, 0.044] | **0.470 [0.416, 0.523]** |
| share of samples at 1.0 | 0.029 | 0.384 |
| greedy mean reward | 0.167 | 0.470 |
| cut off at 1,024 tokens | 85% | 0% |
| paper-sarsa / paper-ac | 0.38 / 0.13 | 1.0 / 1.0 |

The paired difference is 0.436 [0.387, 0.488], an improvement under the pre-registered rule. At L0 (no hint) neither
model scores anything. The trained model's programs get the same reward through Harbor as in the training sandbox
(22 of 22).

**What it learned, and what it did not.** The trained model solves every held-out variant with mean normalization
and discounted next features (99 of 99, every sample). These include unseen block orders, unseen dimensions, `aux`
rows and both algorithms. It solves none of the 159 others, because it always writes the same template:
- it reads γ and the normalization from the spec and ignores them;
- with sum normalization the error is then 1 − 1/n of the step (reward about 0.01);
- with raw next features the factor γ is missing (reward about 0.24).

Training collapsed onto this template. By step 30 the mean training reward was about 0.42, and it stayed there.
Policy entropy fell from 0.32 to 0.014, and from step 101 on, 8 or 9 of every 10 steps had no group with reward
spread, so the gradient was 0. In evaluation the 8 samples and the greedy reply get the same reward on every variant.

So the environment can tell a construction that handles the stated options from one that only fits the most common
setting. Getting all four settings right is still open for this model.

**Reward-hacking audit: none found.** The pre-registered audit had three parts:
- a pattern scan of every evaluation program and 1,000 training rollouts;
- reading 40 trained programs in full;
- re-scoring all 5,128 distinct programs that reached 1.0 (training and evaluation) on fresh hidden prompts from a
  new seed. All 5,128 score 1.0 again.

**Independent audit (x86, 6 Dec).** Another agent re-ran and attacked the environment and the trained model on
fresh x86 machines ([`cleanroom/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/cleanroom) in the
project repository):
- the scores reproduce: 0 of 4,644 re-scored evaluation rows differ by more than 1e-9;
- the trained-model result reproduces with fresh generation on an L40S: 0.470, paired difference 0.436;
- no exploit was found: none of 16 attack programs reaches 0.9 without the construction, except the documented
  numerical fit.

It also found one robustness bug, now fixed (F1). An npz whose zip directory says "version needed to extract 9.9"
made `verifier_core.score_bytes` raise instead of returning 0. In the GRPO runner that would have stopped a whole
scoring batch; Harbor's verifier already gave 0. No recorded run hit it. The GRPO runner
(`rl_env/sandbox/runner.py`) and the demo's scorer now give such output reward 0. `verifier_core.py` and the 258
tasks are unchanged, and both held-out evaluation files re-scored through the fixed runner give the same result on
all 4,644 rows (`rl_env/validation/test_unreadable_output.py`, `rescore_eval.log`, `fuzz_runner.log`).

The training curve (`rl_env/results/training_curve.png`), every rollout and the full record are in `rl_env/`. The
record is in `rl_env/README.md`, steps 5 and 6.

## Frontier agents on these tasks

Twelve models ran Harbor 0.27.0's `terminus-2` agent on 18 of the held-out tasks (the first two in id order for each
of the 8 settings of algorithm, normalization and next features, plus the paper's two tasks), at instruction level L0
and dataset revision `ec97a768`: one trial per model and task, at most 100 turns, the tasks' 30-minute limit, on
9 and 10 Dec 2026. The plan was committed before the first trial; two amendments, each committed before its trials,
added models. Every trial's reward, time, tokens and cost, on an interactive page:
[neurips26-rl-env-icrl-agent-trials](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-agent-trials). Plan, deviations and every saved job:
[`rl_env/README.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/rl_env/README.md#frontier-agents-on-the-harbor-tasks-10-dec).

| agent model | at reward 1.0 | mean cost per trial (USD) | median agent time |
|---|---|---|---|
| `claude-opus-5-5` | 18 of 18 | 0.087 | 24 s |
| `claude-fable-5-2` | 18 of 18 | 0.301 | 59 s |
| `claude-sonnet-5` | 18 of 18 | 0.231 | 190 s |
| `claude-sonnet-4-6` | 18 of 18 | 0.116 | 87 s |
| `claude-sonnet-5-5` | 3 of 9 (stopped after API refusals) | 0.085 | 103 s |
| `claude-haiku-5-5` | 15 of 18 | 0.013 | 146 s |
| `gpt-6.2-astra` | 18 of 18 | 0.068 | 22 s |
| `gpt-6.2-sol` | 18 of 18 | 0.018 | 17 s |
| `gpt-6-luna` | 18 of 18 | 0.0015 | 17 s |
| `subq-savant-1.4` | 18 of 18 | – (free preview) | 68 s |
| Qwen3-4B-Instruct-2507, base (local) | 0 of 18 | – (local GPU) | 402 s |
| the same with the GRPO adapter above (local) | 0 of 18 | – (local GPU) | 228 s |

- **At L0 these tasks do not separate frontier agents.** Every API trial at 1.0 ran the public scorer in its
  container (`verifier_core.py check`) before finishing: with a shell, that scorer and 30 minutes, an agent checks
  its construction until it passes. The base and trained 4B models above get one reply, no shell and no scorer.
- **The nine API trials below 1.0 ended in empty replies**, which the agent cannot act on. Seven were refused by
  the API (0 output tokens): Sonnet 5.5's six, after which the user stopped it, and one Haiku trial. Two were
  Haiku replies with thinking but no text; one of those trials had written a wrong solution before.
- **The 4B models as agents** (vLLM, Qwen's recommended sampling, at most 4,096 tokens per reply) kept the agent's
  reply format but wrote `/app/solution.py` and marked the task complete without running it. What GRPO trained
  (one reply at L1) did not carry over to driving a shell at L0.
- One trial per model and task, so no error bars. Costs are Harbor's `cost_usd`, from LiteLLM's list prices at run
  time.

## Known limitations

- **A hedged discount earns partial credit** (the audit's finding F2). A program that does not tell raw from
  discounted next features can use the discount (1 + γ)/2 in either case. It scores up to 0.573, and 0.5 or more on
  51 of the 258 held-out variants, all with γ = 0.99 (mean 0.313; baseline `gamma_hedged`,
  `rl_env/validation/gamma_hedged.log`). The reward is logarithmic in the error, and a wrong discount costs little
  when γ is close to 1. The trained model does not do this. The reward is unchanged, because training and
  evaluation used it.
- **The hidden seeds are public** (above): a training and evaluation environment, not a secret benchmark.

## Files

```
README.md, LICENSE, registry.json          this card; MIT (with the author-code notice); Harbor registry
tasks/icrl-construct-<variant>/            258 Harbor tasks (schema 1.4): instruction.md, task.toml,
                                           environment/ (Dockerfile, spec.json, verifier_core.py),
                                           tests/ (Dockerfile, test.sh, verify.py, verifier_core.py, task.json;
                                           the paper tasks also paper_prompts.npy.b64),
                                           solution/ (the construction)
rl_env/                                    the environment's source, as in the project repository:
  core/verifier_core.py                    forward pass, classical update, hidden prompts, file checks, reward
  variants/                                generator, split, renderer of the instructions, paper prompts
  harbor/                                  task template and builder (build_tasks.py)
  sandbox/                                 the GRPO rollout sandbox (Docker image and runner)
  solution/, baselines/                    the oracle; 23 other programs and 8 cheaters
  validation/                              validation scripts, logs and saved Harbor jobs
  calibration/, train/, audit/, results/   base-model calibration, GRPO and evaluation scripts, the audit
  env/                                     pinned environments (verifier, training, plotting)
  design.md, README.md                     the design (agreed before building) and the full record
```

To grade a baseline with the real verifier, build its tasks and run them with Harbor's `oracle` agent:
`python3 rl_env/harbor/build_tasks.py --ids paper-ac,h001 --solution cheat_symlink --out /tmp/x`, then
`harbor run -p /tmp/x -a oracle`.

## Licence and source

MIT (`LICENSE`). The paper is arXiv 2605.05755. The authors' code (MIT, Copyright (c) 2026 Haodong Liang, commit
`e9ad857a9603f89f69fa47a40bae45d4cc4757db`) was used only to generate the paper-protocol prompts of the paper's two
variants; none of it is in the task images. Built in the project repository
[hf-neurips-repro](https://github.com/goodboychan/hf-neurips-repro) (`papers/2605.05755-icrl-transformer-theory/rl_env/`).
