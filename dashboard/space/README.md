---
title: NeurIPS 2026 reproductions, Trackio dashboard
colorFrom: indigo
colorTo: gray
short_description: Runs of six NeurIPS 2026 reproductions, from committed logs
license: mit
tags:
 - neurips2026-repro
 - trackio
---

# Trackio dashboard of our NeurIPS 2026 reproductions

The runs of six reproductions from the [ML Intern reproduction hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro),
imported into [Trackio](https://github.com/gradio-app/trackio) 0.46.0 from the result files and logs committed in
[goodboychan/hf-neurips-repro](https://github.com/goodboychan/hf-neurips-repro). Nothing was retrained or re-evaluated
for this dashboard. Each run's config names the files its values come from (`source`) and the git commit they are
read at (`source_commit`). [`dashboard/check_dashboard.py`](https://github.com/goodboychan/hf-neurips-repro/blob/main/dashboard/check_dashboard.py)
reads every value back from the Trackio storage and compares it with its source file; the result is in
[`dashboard/logs/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/dashboard/logs).

| Project | Paper | Runs | Step | Metrics |
|---|---|---|---|---|
| `2605_27946-sgprop` | [2605.27946](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946), synthetic gradients | 488: 40-seed sweep (240), Table 4 rerun on T4 (48), open lead at policy lr 3e-3 (200) | training step (evaluations at 200-1000) | `eval/reward`, `eval/grad_mse` |
| `2605_05755-icrl` | [2605.05755](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755), transformer ICRL | 10: SARSA and actor-critic, seeds 0-4 | training update K | `train/loss`, `cosine/P12`, `cosine/V21`, `heldout/*` (at K = 5000) |
| `2605_25267-qbarrier` | [2605.25267](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.25267), Q-Barrier | 2: SCARED and SCARED + Q-Barrier, seed 42 | epoch (validation every 10) | `val/average_return` |
| `2509_23209-cvicrl` | [2509.23209](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209), CV-ICRL | 484: for each of our two training seeds (0 and 1), the training of its checkpoint (2 tasks) and 240 evaluation streams (2 tasks x 6 arm files x 20); seed 0 `train/...`, `eval/...`, seed 1 `seed1/train/...`, `seed1/eval/...` | epoch (training); completed episode (evaluation) | `train/loss_per_token`, `train/val_loss_per_token`, `eval/episode_return` |
| `2508_18741-softbrm` | [2508.18741](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741), soft BRM | 9: seed sets 0 and 1 x (H 8, 16, 32 i.i.d., H 16 trajectory), and the T = 80,000 check | sample size n | `n_x_excess_msbe/*`, `excess_msbe/*` |
| `2603_20103-fb` | [2603.20103](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103), FB spectral alignment | 35: 7 settings (k, gamma, d) x 5 seeds, run names `k<k>/gamma<gamma>/d<d>/seed<s>` | environment step (validation every 10k) | `val/mean_return`, `test/return_model_top_1`, `test/return_last` |

Pick runs with the filter box (a regular expression on the run name), *Group by* or *Config filters*. Set the
smoothing to 0 to see the values as logged; the links below do that and open a useful subset:

- [2605.27946: backprop and sg_same at SG lr 3e-5, 40 seeds](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2605_27946-sgprop&smoothing=0&run_filter=%5Eseeds_cpu2%2F%28backprop%7Csg_same%2F3e-5%29%2F)
- [2605.05755: all ten runs](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2605_05755-icrl&smoothing=0)
- [2605.25267: both trainings](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2605_25267-qbarrier&smoothing=0)
- [2509.23209: Table 11 arms on SimpleCrossingS9N3, 20 streams each, training seed 0](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2509_23209-cvicrl&smoothing=0&run_filter=%5Eeval%2FSimpleCrossingS9N3%2F%28normal%7Czero%7Cfrozen%29%2Fts0%2F);
  [the same for training seed 1](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2509_23209-cvicrl&smoothing=0&run_filter=%5Eseed1%2Feval%2FSimpleCrossingS9N3%2F%28normal%7Czero%7Cfrozen%29%2Fts0%2F)
- [2508.18741: all curves](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2508_18741-softbrm&smoothing=0) (tick *Log scale X-axis*)
- [2603.20103: k = 10 against k = 1 at gamma 0.95, d 100, 5 seeds each](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2603_20103-fb&smoothing=0&run_filter=%5Ek%2810%7C1%29%2Fgamma0.95%2Fd100%2F)

What each run, step and metric means, and how to rebuild and check the dashboard:
[`dashboard/README.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/dashboard/README.md).
Storage: one SQLite file per project in the Trackio bucket attached to this Space.
