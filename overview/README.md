---
title: "Five NeurIPS 2026 reinforcement-learning claims, re-run"
sdk: static
emoji: "🗂️"
colorFrom: indigo
colorTo: gray
short_description: "5 RL claims re-run: 3 verified, 1 falsified, 1 inconclusive"
license: mit
datasets:
- Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755
- Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-2605.05755
- chans/cvicrl-minigrid-table11-repro
- chans/fb-fourrooms-spectral-repro
- chans/neurips26-repro-traces
- chans/qbarrier-safedarkroom-repro
- chans/sgprop-mnist-bandit-repro
- chans/transformer-icrl-table1-repro
models:
- Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507
- chans/cvicrl-minigrid-seed0
tags:
- neurips2026-repro
---

# Five NeurIPS 2026 reinforcement-learning claims, re-run

Five claims from NeurIPS 2026 reinforcement-learning papers, re-run by AI coding agents (Claude Code and ML Intern). Every number on this page is read from the result files committed in the repository.

| Paper | Claim, as a question | Verdict | Logbook |
|---|---|---|---|
| [2605.05755](https://arxiv.org/abs/2605.05755v2) | When a transformer is trained to do reinforcement learning in context, do its learned weights match the weights the paper builds by hand for SARSA and actor-critic? | **verified** | [Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755) |
| [2605.25267](https://arxiv.org/abs/2605.25267v2) | Does adding the Q-Barrier safety shield to an in-context RL agent (SCARED) bring both more reward and lower safety cost on unseen tasks? | **inconclusive** (reduced scale) | [Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.25267) |
| [2509.23209](https://arxiv.org/abs/2509.23209v2) | A CV-ICRL agent writes itself a running value estimate while it acts. If that note is set to zero or frozen, does the same trained policy lose most of its return? | **verified** (for two training seeds of our own) | [Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209) |
| [2603.20103](https://arxiv.org/abs/2603.20103v5) | In a four-room maze, does a forward–backward (FB) agent reach its goal far more often when each action is repeated 10 times, and does no setting without repetition come close? | **verified** | [Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103) |
| [2605.27946](https://arxiv.org/abs/2605.27946v2) | On a noisy image-classification bandit, does a network trained with synthetic gradients earn more reward than the same network trained with backpropagation, with a gradient-estimation error about 18 times lower? | **falsified** (reward part) | [Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946) |

## Where the numbers come from

The page (`index.html`) is rendered from `data.json`, and both are written by [`build_overview.py`](https://github.com/goodboychan/hf-neurips-repro/blob/main/overview/build_overview.py) in the GitHub repository. It reads each number from a result file committed with the paper; no number is typed by hand. The source files, per paper:

- 2605.05755: [`results/ours.json`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/results/ours.json), [`results/results.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/results/results.md)
- 2605.25267: [`results/summary_paired.json`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.25267-q-barrier-safe-icrl/results/summary_paired.json), [`README.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.25267-q-barrier-safe-icrl/README.md) (the paper's numbers, README text)
- 2509.23209: [`results/seed0/summary.json`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2509.23209-cv-icrl/results/seed0/summary.json), [`results/seed1/summary.json`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2509.23209-cv-icrl/results/seed1/summary.json)
- 2603.20103: [`results/per_seed.csv`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2603.20103-fb-spectral-alignment/results/per_seed.csv), [`results/summary.csv`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2603.20103-fb-spectral-alignment/results/summary.csv) (the paper's values)
- 2605.27946: [`results/modal/seeds_cpu2/analysis/primary_test.csv`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/results/modal/seeds_cpu2/analysis/primary_test.csv), [`results/modal/seeds_cpu2/analysis/subsets.json`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/results/modal/seeds_cpu2/analysis/subsets.json), [`results/mse_baseline/summary.csv`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/results/mse_baseline/summary.csv), [`README.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/README.md) (the paper's MSE values, README text)

The paper's own numbers for 2605.25267 (return and cost) and 2605.27946 (the two MSE values) are in no result file. The script reads them from the claim text quoted in the paper README and says so.

[`check_overview.py`](https://github.com/goodboychan/hf-neurips-repro/blob/main/overview/check_overview.py) recomputes every number from the source files with code of its own (for 2509.23209 from the per-stream returns, for 2605.27946 from the per-run rewards, the 9,880 three-seed subsets included), checks each verdict against the paper README's status line, checks that every Hugging Face link is public (`HfApi(token=False)`) and that every GitHub link points to a file in the repository. Its output: [`logs/check_overview.log`](https://github.com/goodboychan/hf-neurips-repro/blob/main/overview/logs/check_overview.log). The page was checked in headless Chromium at 1366 and 390 px, light and dark ([`check_browser.py`](https://github.com/goodboychan/hf-neurips-repro/blob/main/overview/check_browser.py), [`logs/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/overview/logs)).

Each paper's Space is the full logbook: claim, plan, deviations, results with the paper's numbers next to ours, logs and the verdict. All our artifacts are in the collection [Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026](https://huggingface.co/collections/Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026); every agent session trace is in [chans/neurips26-repro-traces](https://huggingface.co/datasets/chans/neurips26-repro-traces).
