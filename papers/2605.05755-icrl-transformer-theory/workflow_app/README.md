---
title: "Workflow app: transformer vs. SARSA / actor-critic (arXiv 2605.05755)"
emoji: "🔁"
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: "Trained transformer next to the RL update it implements"
tags:
- neurips2026-repro
- paper-2605.05755
- gradio-workflow
- reinforcement-learning
---

# The transformer next to the algorithm it implements (arXiv 2605.05755)

[Paper](https://arxiv.org/abs/2605.05755) ·
[Reproduction page](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755) ·
[README](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.05755-icrl-transformer-theory/README.md) ·
[Checkpoints](https://huggingface.co/datasets/chans/transformer-icrl-table1-repro/tree/42c293d0b385ec5b1d9ead27b9d19ad6e1f75bc4) ·
[Author code](https://github.com/harris-liang/Transformer-in-context-RL/tree/e9ad857a9603f89f69fa47a40bae45d4cc4757db) ·
[App source](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/workflow_app)

*Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement* trains a one-layer
linear-attention transformer on the updates of SARSA and actor-critic, and shows that its learned effective blocks
match a closed-form construction of those updates (Table 1). Our reproduction retrained it from scratch for five
seeds and **verified** the claim (|cos| ≥ 0.99999 for all four blocks at K = 5000). The earlier work this paper builds
on is the classical algorithm itself, so this app runs the two side by side: each trained transformer next to the
SARSA or actor-critic update it was trained to imitate.

## What the app compares

Pick the algorithm (SARSA or actor-critic), the training budget K (100, 500, 1000 or 5000 tasks) and the training
seed (0-4; the paper's is 2).

1. **Returns side by side.** On a test MDP of the paper's random family (9 states, 4 actions, γ = 0.5), the app runs
   the trained transformer in context and the classical teacher update (`model.teacher_update`) with the same random
   streams for transitions and return estimates. It plots the discounted return against the in-context update, with
   the oracle (value iteration) and a uniformly random policy as reference lines. A second panel compares one update
   at a time: on each prompt of the transformer's run, the teacher's update on that same prompt, as
   |transformer − teacher| / |teacher step|. This error is about 1 at K = 100 and about 2e-3 at K = 5000. SARSA
   checkpoints can also run the authors' 3×3 cliff walk (`evaluate_cliff`), scored by the mean number of steps to
   the goal.
2. **Learned blocks against the construction.** Heatmaps of the learned P12 and V21 next to
   `model.theoretical_matrices`, plus the residual after the least-squares scale c. The panel shows the signed
   cosine, the committed value from `ours.json` and c. A second figure shows 1 − |cos| against K for all five
   seeds. A cosine of −1 is the same operator: negating both P and V leaves every output unchanged.
3. **Where the numbers come from.** For the current selection: the checkpoint file with its SHA-256, the dataset
   revision, the committed evaluation files, the author commit, the evaluation settings, and links to the
   reproduction page and README.

For a test MDP 0-99 at K = 5000, the app checks its own run against the corresponding row of the committed
closed-loop evaluation and says whether the two are identical.

**Run time on the free CPU Space:** a SARSA run takes under a second. An actor-critic run takes about 20-25 s: 3000
in-context updates per curve, each collecting 20 sampled transitions in the authors' Python loop. The transformer's
curve appears after about 12 s and the teacher's at the end. The teacher's run cannot start earlier: in the
authors' protocol it begins from the policy the transformer's run ended with. A selection that already ran on the
server shows at once. The app runs one closed-loop run at a time, so a second visitor may wait for the first. The
Blocks and Sources views do not wait for a run; they update within about 3 s.

## Where the numbers come from

- **Checkpoints and committed evaluations:** the Hub dataset
  [`chans/transformer-icrl-table1-repro`](https://huggingface.co/datasets/chans/transformer-icrl-table1-repro) at
  revision `42c293d0b385ec5b1d9ead27b9d19ad6e1f75bc4`. The app reads `{sarsa,ac}_seed{0..4}/checkpoint_{100,500,1000,5000}.pt`,
  the K = 5000 closed-loop evaluations `*_checkpoint_5000_control.{npz,json}` (100 test MDPs each) and `ours.json`.
  At start-up it downloads these 61 files at that revision and checks each one against the SHA-256 listed in
  `core.py` (`HUB_SHA256`). The reproduction trained them with the authors' `train.py`. This app does no training.
- **Author code:** `model.py`, `environments.py`, `protocol.py`, `train.py` and `evaluate.py` of
  [harris-liang/Transformer-in-context-RL](https://github.com/harris-liang/Transformer-in-context-RL) at commit
  `e9ad857a9603f89f69fa47a40bae45d4cc4757db`, copied unchanged into [`author_code/`](author_code/) (MIT License,
  Copyright (c) 2026 Haodong Liang). The app checks their SHA-256 at start-up.
- **Settings:** the authors' `evaluate.py` defaults, the same settings as the committed evaluation: SARSA 100 and
  actor-critic 3000 in-context updates, windows of 20 transitions, a return estimate every 10 updates from 32
  episodes of 50 steps, and test-MDP seeds drawn from `default_rng(0)`. `core.run_control` replays test MDP *i* of
  `evaluate.evaluate` on its own. That includes the actor-critic random draws of the earlier test MDPs, so its
  result is row *i* of a full evaluation.

## Correctness test

[`test_app.py`](test_app.py) runs the app's functions at the settings of the committed evaluation; its output is
[`logs/test_app.log`](logs/test_app.log). The 1000 rows are the 100 test MDPs of each of the 10 K = 5000
checkpoints. Each row is compared three ways: the app, the authors' unchanged `evaluate()` run on the same machine,
and the committed rows.

The test ran on an aarch64 machine. The committed rows were written on x86.

- **App against the authors' code on the same machine: 1000 of 1000 rows identical.** That covers every point of
  both curves, the oracle, the random policy and the task seed. Replaying one test MDP in the app gives exactly what
  the authors' full evaluation gives for that MDP.
- **App against the committed rows:**
  - SARSA: 500 of 500 rows identical, and the 100-MDP means equal `*_control.json` and the `heldout` entries of
    `ours.json` exactly.
  - Actor-critic: 456 of 500 rows identical. The other 44 differ by between 1e-15 and 0.14, and the authors'
    `evaluate()` gives exactly the same 44 rows on the same machine. So the cause is the machine, not the app. Over
    3000 closed-loop updates, a last-bit float32 difference between CPUs can change one sampled action, and the
    run then follows another trajectory.
  - Actor-critic 100-MDP means: they differ from the committed ones by at most 4.7e-4 for seeds 0, 1 and 2, and
    are equal for seeds 3 and 4.

  The Table 1 verdict rests on the cosines, not on these returns.
- **Blocks:** the scale factors are equal bit for bit (80 of 80). The double-precision cosines are equal bit for bit
  for 20 of 80, and the others are within 1.1e-15 (the check passes at 1e-12). The authors' float32
  `cosine_similarity`, which the app does not show, differs from the committed values by up to 8.3e-7.
- **Cliff walk:** there are no committed numbers. The app's curve equals `evaluate_cliff` at 50 and 100 updates
  for all five SARSA seeds.
- **Parallel runs:** two actor-critic runs in parallel threads each give their committed row. The authors'
  protocol draws the actor-critic initial parameters from torch's global random stream, so `core.iter_control`
  holds a lock whenever it seeds or draws from that stream, and the app runs one closed-loop run at a time.
  Without the lock, both runs come out wrong; the headless browser check found this when a selection change and a
  button press ran together.
- **App handlers:** each view runs. The full test took 569 s with 8 workers. One actor-critic test MDP
  takes about 4 s on one core (3000 updates per curve); a SARSA test MDP takes 0.1 s.
- **Live check (this Space, x86, free CPU, app commit e53de2e; headless Chromium at 390 and 1366 px):**
  - Each view loads and runs, and the page is exactly as wide as the screen in every view.
  - Actor-critic seed 2, test MDPs 54 and 6 come out identical to the committed rows. These are two of the 44 rows
    that differ on aarch64, which confirms the machine explanation above.
  - An actor-critic run takes 22-23 s; the transformer's curve shows after about 12 s.
  - The only console error is a 404 for the Hub organisation's avatar (`huggingface.co/api/users/.../avatar`),
    which the Spaces page requests. The app does not.

## What the app does not show

- No new training and no new claim: it replays checkpoints that the reproduction trained. The verdict and the
  numbers of the reproduction are unchanged.
- It covers only the four budgets K = 100, 500, 1000 and 5000, the paper's random 9-state MDP family and the SARSA
  cliff walk. The paper's MountainCar runs and its ReLU, softmax, two-head and raw-score ablations are not included.
- It runs one test MDP at a time. The 100-MDP means are quoted from the committed files, not recomputed.
- The committed files have closed-loop numbers only for K = 5000. Runs at K < 5000 and the cliff walk are computed
  live and have nothing to be checked against.
- In the authors' actor-critic evaluation, the transformer and the teacher start from different random initial
  parameters. The teacher's first window is also collected with the policy that the transformer's run ended with.
  The app keeps this protocol, so its numbers equal the committed ones, and it says so next to the plot.

## Run it locally

```bash
pip install -r requirements.txt     # Python 3.12; the CPU torch wheel comes from the extra index in the file
python app.py                       # http://127.0.0.1:7860
python test_app.py --workers 8      # about 10 min on 8 cores; --quick checks test MDPs 0 and 1 only
```

## Files

| File | What it is |
|---|---|
| `app.py` | The Gradio interface: plots, tables and texts |
| `core.py` | Pinned inputs (dataset revision, SHA-256 lists) and the functions the app runs: `run_control` / `iter_control`, `run_cliff`, `block_stats` |
| `author_code/` | Unchanged copies of the authors' files and their license |
| `test_app.py`, `logs/test_app.log` | The correctness test and its output |
| `requirements.txt` | Every package pinned (gradio 6.33.0, torch 2.8.0+cpu, numpy 2.0.2, matplotlib 3.9.4) |

The app is MIT licensed, like the reproduction repository. The files in `author_code/` keep the authors' MIT
license.
