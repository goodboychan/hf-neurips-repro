---
title: "Seed explorer: sgprop Table 4 (arXiv 2605.27946)"
emoji: 🎲
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Pick 3 of 40 seeds; does Table 4's sgprop gap appear?
datasets:
- chans/sgprop-mnist-bandit-repro
tags:
- neurips2026-repro
- paper-2605.27946
- falsification
- gradio
---

# Seed explorer for the 2605.27946 falsification

The paper ([arXiv 2605.27946](https://arxiv.org/abs/2605.27946v2), Table 4) reports from 3 seeds that a SparseNet
trained with synthetic gradient propagation (sgprop) beats backprop in clean reward on the MNIST contextual bandit by
0.08-0.11 at steps 400-1000. Our reproduction ran the authors' code (`jackyzyb/sgprop` at `fb5c6e6`) at the Table 4
settings with 40 seeds and found that the advantage does not reproduce
([reproduction page](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946),
[README](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/README.md)).
One question a reader may ask is whether the paper simply drew 3 lucky seeds. This app lets you try that yourself.

**What it shows**

1. **Your seeds.** Pick 3 seeds (or more) of seeds 0-39 and an SG learning rate, or let the app pick the lr on those
   seeds as the authors' sweep summarizer does (best mean sgprop reward at step 1000). You get the rows a paper with
   those seeds would print (mean ± SEM at steps 200-1000), the gap next to the paper's, and the claim's own check
   step by step: is sgprop ahead of backprop by more than the combined SEMs at every step 400-1000?
2. **Among all subsets.** Where that subset sits among all 9,880 subsets of 3 seeds: the distribution of the gap at
   one step, with the paper's gap marked, and how many subsets pass the claim's check or reach the paper's gap at
   every step 400-1000 (0 of 9,880 at the Table 4 settings). Buttons find the subset closest to the paper's gap
   and the one closest to Table 4's two rows.
3. **The held-out test.** The pre-registered result (SG lr chosen on seeds 0-9, gap on seeds 10-39 with 95%
   t-intervals) as a fixed reference.
4. **What the MSE number measures.** For your seeds, the gradient-estimation MSE of backprop (backprop runs) and of
   sgprop (sg_same runs at the SG lr above), each next to an estimator that always outputs zero (its MSE is ‖t‖²,
   the squared size of the target gradient), at steps 200-1000. The zero estimator is lower than both, so the MSE
   mainly measures how large the estimates are, not how accurate they are (README, *What the MSE number measures*).
   This view covers the runs at the Table 4 settings only.

A switch selects the open lead instead: sgprop at policy lr 3e-3 (the default in `train.py`) against backprop at
1e-3, 40 seeds, also excluded.

**Where the numbers come from.** The app runs no training. It reads the committed per-run rows of the 40-seed
sweeps (`results/modal/seeds_cpu2/analysis/runs_long.csv` and `results/modal/seeds_cpu2_plr3e-3/analysis/runs_long.csv`,
Modal CPU runs of the authors' code) and computes every statistic at start-up with the functions of
`scripts/analysis_seeds.py`, the analysis committed before those runs (gap, SEM, combined SEM, the claim's check,
SG lr selection, all 3-seed subsets). The paper's numbers are Table 4 (Appendix K.1), as coded in that script.
The MSE view reads the committed per-run file `results/mse_baseline/seeds_cpu2_overall.csv` (the same runs, scope
`overall`, with `zero_mse` = ‖t‖²) and summarizes it with `describe()` of `scripts/mse_baseline.py`.

**Checked.** `test_explorer.py` compares the app's numbers with the committed analysis outputs: the subset shares
with `subsets.json`, the held-out panel with `primary_test.csv` and its decision with the committed report, and,
for all 9,880 subsets under every SG lr setting, the "Your seeds" result with the all-subsets table. For the MSE
view it compares all 40 seeds at every SG lr with the committed `results/mse_baseline/summary.csv`, the per-run file
with the committed `runs_long.csv`, and, for 54 seed selections, every shown cell with a plain recomputation from the
per-run file. Its output is in [`logs/test_explorer.log`](logs/test_explorer.log).

**Files.** `app.py` (Gradio UI), `core.py` (numbers), `test_explorer.py`, `requirements.txt` (pinned direct
dependencies) and `requirements.lock.txt` (full resolved set); `scripts/` and `results/` are copies of the committed
files of the reproduction, staged by
[`explorer/stage_space.sh`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/explorer/stage_space.sh).

Run it locally (Python 3.12):

```bash
pip install -r requirements.txt
python app.py               # http://127.0.0.1:7860
python test_explorer.py     # about 6 min; exit 0 if every check passes
```

Code: MIT. Results and data: from the reproduction repository
([goodboychan/hf-neurips-repro](https://github.com/goodboychan/hf-neurips-repro)).
