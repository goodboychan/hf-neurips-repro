# Spectral Alignment in Forward–Backward Representations via Temporal Abstraction

- arXiv: https://arxiv.org/abs/2603.20103v5
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2603.20103
- Authors: Seyed Mahdi Basiri Azad, Jasper Hoffmann, Iman Nematollahi, Hao Zhu, Abhinav Valada, Joschka Boedecker
- Status: **verified** (all 35 runs: 7 settings × 5 seeds, 1M steps each; tests on 50 episodes)
- Agent: Claude Code
- Compute: Many small runs (~1.5 GB RAM each) in parallel

## Claim (from the hackathon claim list)

> In continuous Four-Rooms (γ = 0.95, d = 100), FB with action repetition k = 10 reaches a mean return of about 0.87, versus about 0.20 without repetition (k = 1); and at k = 1 no tested embedding dimension (d = 25, 100, 400) or discount (γ = 0.9, 0.99, 0.999) gets above about 0.21.

Source in the paper: Figure 4 (a, b, c), page 8

## Reproduction details (from the claim list)

- **Metric**: Mean episodic return (success rate under sparse 0/1 reward, higher is better), each model evaluated on 50 episodes; error bars are 95% confidence intervals over 5 seeds; values below are read off the plot and approximate
- **Compared against**: FB with action repetition k ∈ {3, 5, 10, 20, 50} vs. standard FB (k = 1) in the same environment, architecture and training budget; k = 1 also swept over d and γ as stronger baselines
- **The claim is falsified if**: With 5 seeds in continuous Four-Rooms at γ = 0.95, d = 100, the k = 10 agent's mean return is not clearly above the k = 1 agent's (95% CIs overlap or the gap is below ~0.3), or some k = 1 configuration with d ∈ {25, 100, 400} or γ ∈ {0.9, 0.99, 0.999} reaches a return comparable to k = 10.
- **Author code**: https://github.com/erfi/spectral_alignment (pinned at commit 79454f73f02bb0f16bb21a563cc0e93ec8170462)
- **Compute the authors report**: Paper reports each1M-step state-observation training run on one RTX2080 Ti, about12 h,1.5 GB RAM; image runs18 h/13 GB are a different scope. Full five-seed comparison requires multiple runs.

## Plan

Task for the Claude Code session: [`task.md`](task.md).

- [x] Clone the author repo at the pinned commit (submodule `third_party/ogbench` at `e87266e`); read the training,
      evaluation and plotting code (notes below).
- [x] Pinned environment from the authors' `uv.lock` ([`env/`](env/)).
- [x] Timing runs ([Timing and cost](#timing-and-cost)): one run alone (k = 1 and k = 10) and 4 and 8 runs side
      by side under MPS on a free GPU; the first k = 1 and 4-run sets (no MPS) shared the GPU with other jobs.
- [x] Group A, core: k = 1 and k = 10 at γ = 0.95, d = 100, 5 seeds each (10 runs; 3 Dec, 01:45–13:56 KST,
      all 10 side by side, all finished with `STATUS=ok`).
- [x] Falsification rule on group A, reported before B and C start: rule 1 passes (below).
- [x] Group B: k = 1, d ∈ {25, 400}, γ = 0.95, 5 seeds each (10 runs; 3 Dec 15:57 – 4 Dec 04:50 KST).
- [x] Group C: k = 1, γ ∈ {0.9, 0.99, 0.999}, d = 100, 5 seeds each (15 runs; 4 Dec 04:50–23:56 KST).
- [x] Evaluate every run on `model_top_1.zip` and `last_1000000.zip` (50 episodes each); tables, figure, verdict.
- [x] Space page and Hub dataset: staged and scanned (`scripts/stage_space.sh`, `scripts/stage_dataset.sh`), uploaded
      by the user with `scripts/publish_hub.py` on 5 Dec (dataset commit `6ff6a22`, Space commit `b2d709d`); checked
      after upload: same file lists as the staged folders, all 177 large files match `SHA256SUMS`, page and figures
      served.
- [x] Dashboard: `dashboard/add_paper.sh 2603.20103 --validation-hub chans/fb-fourrooms-spectral-repro@6ff6a22aff56a631a20ef2ebf3db0df5f5af78cc`,
      run by the user on 5 Dec: 35 runs, 3,605 values, all identical on read-back (`dashboard/logs/`); card row added.

## How the authors' code trains and evaluates (what we run)

- **Environment.** OGBench `pointmaze-rooms-navigate-v0` from the authors' fork: a 9×9 four-rooms maze, state
  observation = (x, y), 2-D continuous action, 1000-step time limit. Each reset draws one of 105 start/goal pairs
  (the 5 OGBench evaluation tasks plus 100 random pairs drawn from the free cells when the environment is built)
  and adds position noise. Reward is 1 when the agent is within 1.0 of the goal, and the episode ends there, so
  the return of an episode is 0 or 1 and the mean return is a success rate.
- **Action repeat.** `ActionRepeatWrapper` repeats each action k times outside the time limit, so the limit stays
  at 1000 physics steps (100 agent steps for k = 10). A training step is one agent step plus one gradient update,
  so a 1M-step k = 10 run simulates 10M physics steps.
- **Training** (`base.py`, `fbrl.py`): 1M steps, the first 2000 with random actions and no updates, batch 512,
  online replay only (no offline dataset for rooms), RBF encoder (15×15 grid, σ = 2) for state and goal,
  forward net = ensemble of 2 MLPs [512, 512], backward net and actor [256, 256], learning rates 1e-5 (F) and
  1e-6 (B, actor), z = 50/50 mix of Gaussian and backward-embedded visited states, z held for 10 steps.
  The training reward is never used.
- **Validation and checkpoint selection.** Every 10k steps (101 times) the agent is run on 20 episodes; the
  mean return goes to `evaluations.npz`. `model_top_1.zip` is overwritten whenever the validation mean is
  **≥** the best so far, so it is the latest checkpoint with the highest 20-episode validation return.
  `last_<step>.zip` is the most recent checkpoint.
- **Test.** `main.py mode=evaluate load_model_path=<run>/model_top_1.zip` runs 50 episodes with the policy's
  mean action (deterministic) and writes `test_evaluations__model_top_1.npz`. The process is seeded with
  `train.seed`, which defaults to 0 in evaluate mode, so every model is tested on the same 50 start/goal draws.
  The paper's Figure 4 bars are these files.
- **Plotted mean and interval** (`get_evaluation_stats` in `visualize_utils_FBRL.py`): per seed, the mean of
  its 50 test returns; per setting, the mean over seeds ± `1.96 * np.std(x) / sqrt(n)` (population std,
  ddof = 0, normal quantile). With 5 seeds this is about 0.63 of the width of a Student-t 95% interval
  (`2.776 * std(ddof=1) / sqrt(5)`). We report both. The plotting script globs every
  `test_evaluations__model_top_1.npz` below an experiment folder, so a repeated seed would be counted twice;
  our analysis takes exactly one run directory per seed (the one named in the run's log).

### Selection effect of `model_top_1.zip`

The test returns of `model_top_1.zip` are measured on 50 fresh episodes, so they are not inflated by the
noise of the 20-episode validation value that picked the checkpoint. The choice of checkpoint itself still
uses the task success signal: the reported number is the best of 101 points of the training curve, not where
training ends. For a flat or unstable curve (the paper reports this for k = 1 and for γ = 0.999) the best of
101 noisy 20-episode values mostly picks checkpoints that were lucky on validation, and their test return falls
back toward the curve's level; for a curve that rises and then collapses, the selection keeps the peak. This
favours both arms of the comparison, but not necessarily equally. As a check we also test `last_1000000.zip`
with the same 50 episodes and report it next to the paper's protocol.

### Differences between the paper and the code (not our deviations)

- Appendix A says each model is evaluated on 50 episodes "to get the final performance or on each validation
  step"; the code validates on 20 episodes (`train.eval_episodes: 20`) and tests on 50.
- Table 1 lists hidden layers [256, 256] for the forward network; the code's `EnsembleForwardNet` uses
  [512, 512] (backward net and actor [256, 256], as in the table). We run the code as released.
- The paper does not say that the test uses the best validation checkpoint; the code and the authors' plotting
  script do.

## Falsification rule as we apply it (fixed before any run)

Per setting, the mean over 5 seeds of the 50-episode test return of `model_top_1.zip` (the paper's protocol),
with the authors' 95% interval (1.96 · std / √n, ddof = 0):

1. **Core (group A).** The claim survives only if mean(k = 10) − mean(k = 1) ≥ 0.3 **and** the two intervals do
   not overlap.
2. **Stronger k = 1 baselines (groups A–C).** A k = 1 setting (d ∈ {25, 100, 400} at γ = 0.95, or
   γ ∈ {0.9, 0.99, 0.999} at d = 100) is *comparable to k = 10* if its interval overlaps the k = 10 interval or
   its mean is less than 0.3 below the k = 10 mean. Any comparable setting falsifies the claim.

Verdict: **verified** if both rules pass, **falsified** if either fails, **inconclusive** if a setting has fewer
than 5 finished seeds. The same rules are also evaluated with Student-t intervals and on `last_1000000.zip`;
these are robustness checks, and if they change the outcome we say so. Rule 1 is reported to the user as soon as
group A finishes, before B and C start. The code is in [`scripts/analyze.py`](scripts/analyze.py).

## Timing and cost

Timing runs ([`scripts/timing.sh`](scripts/timing.sh), logs in [`logs/timing/`](logs/timing/), summary
[`results/timing.md`](results/timing.md) from [`scripts/timing_summary.py`](scripts/timing_summary.py)):
the real configuration for 10k steps (validation at step 0, 2k random-action warmup steps, 8k training steps,
validation at step 10k), each run in its own `systemd-run` unit with a 6 GiB CUDA cap, while
[`scripts/monitor.py`](scripts/monitor.py) sampled GPU use, RAM and per-run CPU every 5 s. "s / step" divides
the time between the two validations by 8000, so it is an upper bound (the 2000 warmup steps are cheaper).
A projected 1M-step run is 100 × (10k steps + one validation).

| Set | Runs side by side | k | s / step | Validation (s) | Projected 1M-step run | GPU shared with |
|---|---|---|---|---|---|---|
| `n1_k10` | 1 | 10 | 11.9 ms | 2 | **3.4 h** | nothing (clean) |
| `n1_k1_r2` | 1 | 1 | 16.4 ms | 9–10 | **4.8 h** | nothing (clean) |
| `n4_mps` | 4, as MPS clients | 1 and 10 | 19.2–19.8 ms each | 10–11 (k=1), 2 (k=10) | **5.6 h** each | only our MPS server |
| `n8_mps` | 8, as MPS clients | 1 and 10 | 33.5–33.8 ms each | 10–13 (k=1), 3 (k=10) | **9.5–9.7 h** each | only our MPS server |
| `n1_k1` | 1 | 1 | 43.1 ms | 10 | 12.3 h | 2 other GPU jobs for the second half |
| `n4` | 4 | 1 and 10 | 87–88 ms each | 22–24 (k=1), 3–4 (k=10) | ~25 h each | another GPU job for most of the window |
| `n8` | 8 | 1 and 10 | — | — | — | stopped by us after 1 min: another long GPU job started |

What the numbers say:

- **A run is launch- and sync-bound, not compute-bound.** Each run holds one CPU core at 96–100%, about
  1.8 GiB RSS and 0.4 GiB GPU memory, while the GPU is about half busy. The training step syncs with the GPU
  many times (one `.item()` per parameter in `grad_norm`, eleven logged losses), so a step alone costs 12 ms
  (k = 10) to 16 ms (k = 1)
  regardless of the small batch.
- **Sharing the GPU without MPS costs throughput instead of adding it.** The k = 1 run slowed from the
  k = 10-like rate to 43 ms per step once two other processes shared the GPU, and four runs side by side ran at
  87 ms per step each (22 ms per step in aggregate, against 12 ms for one run alone). Most of that window was
  also shared with another GPU job, so these are not clean numbers, but neither shows any gain from parallel runs:
  without MPS, the GPU time-slices between CUDA contexts. `run.sh` therefore has an opt-in private NVIDIA MPS
  server (`./run.sh mps-start`, `MPS=1`; only our processes connect to it), which lets kernels of several runs
  share the GPU.
- **With MPS (measured on a free GPU, 3 Dec), 4 runs side by side stay close to the single-run speed; 8 do
  not.** Four runs as MPS clients take 19–20 ms per step each, against 16.4 ms for k = 1 and 11.9 ms for k = 10
  alone: a k = 1 run is 17 % slower, a k = 10 run 66 % slower, and the GPU does 3.4 times the work of one
  run (0.71 against 0.21 runs per hour, GPU 90 % busy). Eight runs take 34 ms per step each, twice the single
  k = 1 run, with the GPU 96 % busy: it is saturated, and eight runs finish only 17 % more runs per hour than
  four (0.83 against 0.71).
- RAM and CPU are not constraints: 1.8 GiB and one core per run, so 8 runs need about 15 GiB and 8 of the 20
  cores.

Projected wall time from the measured per-run times, groups run one after the other, P runs side by side
(a group of 10 at P = 8 is a wave of 8 at 9.7 h, then 2 runs at about single-run speed). The per-run times
are upper bounds (see above). The 70 tests (50 episodes each) come on top; a 20-episode validation takes
10 s for k = 1, so they should take well under 1 h.

| Plan | Group A (10 runs) | Group B (10 runs) | Group C (15 runs) | All 35 |
|---|---|---|---|---|
| Local GPU, one run at a time (4.8 h for k = 1, 3.4 h for k = 10) | ~41 h | ~48 h | ~72 h | ~161 h (6.7 days) |
| Local GPU, MPS, 4 side by side (5.6 h per run) | ~16 h | ~16 h | ~22 h | ~54 h (2.3 days) |
| Local GPU, MPS, 8 side by side (9.7 h per run) | ~15 h | ~15 h | ~19 h | **~49 h (2 days)** |
| Local GPU, MPS, a whole group at once (10, 10, 15 runs; not measured: assumes the 8-run throughput, 0.83 runs per hour; 15 runs use 15 of 20 cores) | ~12 h | ~12 h | ~18 h | ~42 h |
| 8-GPU node, one run per GPU, no MPS, if a run there is as fast as here (not measured) | ~10 h (2 waves) | — | — | ~24 h (5 waves) |
| 8-GPU node, MPS, 4–5 runs per GPU, if a GPU there does what this one does (not measured) | — | — | — | ~6–7 h (1 wave) |

All local plans assume the GPU stays otherwise free: another GPU job on it time-slices against our MPS server
and slows both.

`./run.sh queue -j N --gpus 0,1,...,7 $(./run.sh runs A B C)` starts any subset of runs with GPUs assigned
round-robin (or per run as `K:GAMMA:ZDIM:SEED@GPU`), as `systemd-run` units or, where systemd is not available,
background jobs (`LAUNCH=bg`). No paid compute has been used.

**Decisions (user):** first, run the sweep on a rented 8-GPU node; then (2 Dec) put the node on hold until the
MPS timing on the free local GPU was done (3 Dec, above); then (3 Dec) run all 35 runs locally under MPS, no
rented node, groups in order, with the falsification rule on group A reported before B and C start.

**How the runs are launched:** one private MPS server (`fb2603-mps`), one `systemd-run` unit per run, a queue
unit per group and a monitor unit sampling GPU, RAM and CPU every 60 s into [`logs/monitor/`](logs/monitor/).
Group A ran all 10 side by side (3 Dec, 01:45–13:56 KST; 12.6 h for k = 1, 11.7 h for k = 10); queue output in
[`logs/train/queue_A.log`](logs/train/queue_A.log), one log per run in [`logs/train/`](logs/train/). Groups B and
C ran as one queue, B first, 10 side by side (after the user saw the group A result): B from 3 Dec 15:57 to
4 Dec 04:50 KST, C in waves of 10 and 5 until 4 Dec 23:56 (12.7 h per run with 10 side by side, 7 h for the
last 5); queue output in [`logs/train/queue_BC.log`](logs/train/queue_BC.log). All 35 runs ended with
`STATUS=ok`, none was restarted. Of the 70 tests, one did not start on the first pass: its check for the MPS
server timed out while nine other tests were starting, although the server was up
([`logs/eval/evaluate_BC.log`](logs/eval/evaluate_BC.log)); `run.sh` now retries that check, and the test ran on
the second `./run.sh evaluate`. An unrelated idle process attached 2.4 GiB of GPU memory during the last 8 h
of group C; the runs' speed did not change (424–442 s per 10k steps after, 432–438 s before).

### Running on a rented multi-GPU node

[`scripts/node.sh`](scripts/node.sh) runs the whole sweep in five stages. Needs Linux (x86_64 or aarch64),
an NVIDIA driver, `git`, [`uv`](https://docs.astral.sh/uv/) and `python3`; about one CPU core and 2 GiB of
RAM per run. The locked torch is the CUDA 13.0 build (driver ≥ 580); on an older driver `setup` installs the
same torch 2.14.1 built for CUDA 12.6 instead and records it in `logs/env/`.

```bash
git clone <this repo> && cd <repo>/papers/2603.20103-fb-spectral-alignment
bash scripts/node.sh setup                                   # ~5 min: env from uv.lock, node recorded in logs/env/
bash scripts/node.sh timing                                  # ~15-20 min on GPU 0: 1 run alone, 4 and 8 under MPS
nohup bash scripts/node.sh train 5 > logs/node_train.out 2>&1 &   # all 35 runs, 5 per GPU as MPS clients
bash scripts/node.sh evaluate                                # 70 tests (top_1 and last), tables, figure
bash scripts/node.sh pack                                    # fb2603-node.tgz: logs, results, checkpoints
```

If the node's timing shows that MPS does not keep the single-run speed with several runs per GPU,
`MPS=0 bash scripts/node.sh train 1` runs one run per GPU instead (5 waves). Checked locally: the MPS server
starts, a run connects as an MPS client and finishes, and the analysis and falsification rule pass
[`scripts/test_analyze.py`](scripts/test_analyze.py) on synthetic results. MPS sockets need a short folder
path (`MPS_DIR`, default `$XDG_RUNTIME_DIR/fb2603-mps-<uid>`): the daemon exits without a message when the
path is long.

## Deviations from the paper

- Hardware: NVIDIA GB10 (aarch64, CUDA 13, memory shared with the CPU) instead of an RTX 2080 Ti; torch
  2.14.1+cu130 from the authors' lock file. Runs are not bitwise comparable to the authors' runs.
- Weights & Biases logging disabled (`WANDB_MODE=disabled`); it only feeds the Bellman-error plots, which are not
  part of the claim. Validation returns are still written to `evaluations.npz`.
- Only the settings of the claim are run (k ∈ {1, 10}; not k ∈ {3, 5, 20, 50} from Figure 4a, nor k > 1 in 4b–c).
- Execution only, not a change to the method: up to 10 runs share one GPU as clients of an NVIDIA MPS server.
  Each run still has its own process, seed and CUDA context; GPU arithmetic is not bitwise deterministic either
  way.

## Results

All 35 runs. Mean test return = success rate over 50 test episodes per seed, averaged over 5 seeds; 95%
intervals with the authors' rule (1.96 · std / √n) and, after it, the Student t interval. Full tables:
[`results/results.md`](results/results.md); per seed: [`results/per_seed.csv`](results/per_seed.csv); figure:
[`results/figure4_reproduction.png`](results/figure4_reproduction.png) (PDF alongside); validation curves:
[`results/validation_curves.png`](results/validation_curves.png).

`model_top_1.zip` (the latest checkpoint with the best 20-episode validation return; what the paper plots):

| Group | Setting | Paper | Ours | 95% CI, authors | 95% CI, t | Per seed |
|---|---|---|---|---|---|---|
| A | k = 10, γ 0.95, d 100 | ~0.87 | **0.896** | [0.860, 0.932] | [0.839, 0.953] | 0.92, 0.84, 0.96, 0.88, 0.88 |
| A | k = 1, γ 0.95, d 100 | ~0.20 | **0.108** | [0.080, 0.136] | [0.063, 0.153] | 0.12, 0.06, 0.08, 0.14, 0.14 |
| B | k = 1, γ 0.95, d 25 | ≤ ~0.21 | **0.128** | [0.083, 0.173] | [0.056, 0.200] | 0.12, 0.12, 0.06, 0.22, 0.12 |
| B | k = 1, γ 0.95, d 400 | ≤ ~0.21 | **0.148** | [0.115, 0.181] | [0.097, 0.199] | 0.16, 0.08, 0.18, 0.18, 0.14 |
| C | k = 1, γ 0.9, d 100 | ≤ ~0.21 | **0.100** | [0.075, 0.125] | [0.061, 0.139] | 0.10, 0.06, 0.08, 0.12, 0.14 |
| C | k = 1, γ 0.99, d 100 | ≤ ~0.21 | **0.160** | [0.138, 0.182] | [0.125, 0.195] | 0.18, 0.14, 0.12, 0.18, 0.18 |
| C | k = 1, γ 0.999, d 100 | ≤ ~0.21 | **0.144** | [0.121, 0.167] | [0.107, 0.181] | 0.14, 0.14, 0.16, 0.10, 0.18 |

`last_1000000.zip` (final checkpoint; selection check): k = 10 0.912 [0.878, 0.946]; k = 1 at γ 0.95, d 100
0.148; d 25 0.092; d 400 0.148; γ 0.9 0.112; γ 0.99 0.192 [0.158, 0.226]; γ 0.999 0.128.

Falsification rule (fixed before any run, [above](#falsification-rule-as-we-apply-it-fixed-before-any-run)):

| Rule | `model_top_1`, authors' CI | `model_top_1`, t CI | `last`, authors' CI | `last`, t CI |
|---|---|---|---|---|
| 1: k = 10 − k = 1 ≥ 0.3 and intervals apart | 0.788, apart | 0.788, apart | 0.764, apart | 0.764, apart |
| 2: no k = 1 setting comparable to k = 10 | best k = 1: 0.160, gap 0.736 | same | best k = 1: 0.192, gap 0.720 | same |
| Outcome | **verified** | verified | verified | verified |

![Figure 4 reproduction](results/figure4_reproduction.png)

What the runs show:

- **Temporal abstraction is the only thing that helps.** k = 10 reaches 0.90; every k = 1 setting stays
  between 0.10 and 0.16, whatever the embedding dimension or discount. The highest upper interval end of any
  k = 1 setting is 0.200 and the best single k = 1 seed is 0.22, against a lowest k = 10 seed of 0.84. An
  untrained policy scores 0.00 at either k (validation at step 0), so k = 1 learns a little and k = 10 a lot.
- **k = 10 matches the paper** (0.90 against ~0.87). **Our k = 1 baseline is lower than the paper's** (0.11
  against ~0.20 at γ 0.95, d 100), and the authors' interval [0.08, 0.14] excludes 0.20. All six k = 1
  settings are at or below the paper's "about 0.21" ceiling, so the lower values agree with the claim's
  second part; but the paper's own k = 1 number does not reproduce. We have no explanation from the code; the
  hardware and the CUDA build differ (see Deviations), and the test is 50 episodes with one fixed seed.
- **The checkpoint selection does not create the gap.** The final checkpoints give the same picture (0.91
  against 0.09–0.19). For k = 1, `model_top_1` picks a validation peak of 0.20–0.50 on 20 episodes that the 50
  test episodes do not confirm (0.06–0.22): at k = 1 the pick follows validation noise. For k = 10, the picked
  checkpoints had a validation return of 1.00 and test at 0.84–0.96.
- **Validation curves** (20 episodes every 10k steps): k = 10 climbs to about 0.9 by 700k steps; every k = 1
  setting stays flat below about 0.26 for the whole million steps (γ 0.99 highest).

## Verdict

**Verified.** With 5 seeds at γ 0.95, d 100, k = 10 reaches 0.896 [0.860, 0.932] against 0.108 [0.080, 0.136]
for k = 1: a gap of 0.79 with the intervals far apart. No k = 1 setting with d ∈ {25, 100, 400} or
γ ∈ {0.9, 0.95, 0.99, 0.999} gets above 0.16 (highest interval end 0.20), far from k = 10. The verdict holds with
the t-interval and with the final instead of the best-validation checkpoint. One part of the figure does not
reproduce: our k = 1 baseline at γ 0.95, d 100 is 0.11, not ~0.20; that difference makes the gap larger, not
smaller.

## Artifacts

- Run script: [`run.sh`](run.sh) (`./run.sh all`; see its header for subsets and GPU indices)
- Environment: [`env/`](env/)
- Logs: [`logs/`](logs/): `train/` (one log per run, queue logs), `eval/` (one log per test), `monitor/` (GPU,
  RAM and CPU every 60 s), `timing/`
- Results: [`results/`](results/) (tables, per-seed CSV, figures), made by [`scripts/analyze.py`](scripts/analyze.py),
  whose rule logic is checked by [`scripts/test_analyze.py`](scripts/test_analyze.py)
- Evaluation files of every run (validation history, both tests, config; 2 MB): [`results/eval_files/`](results/eval_files/);
  `./run.sh reanalyze` rebuilds all of `results/` from them in about a second
- Checkpoints that the verdict uses (`model_top_1` and `last_1000000` of all 35 runs, 1.8 GB) with the evaluation
  files: Hub dataset [chans/fb-fourrooms-spectral-repro](https://huggingface.co/datasets/chans/fb-fourrooms-spectral-repro)
  (card: [`hub/dataset_card.md`](hub/dataset_card.md); staged by [`scripts/stage_dataset.sh`](scripts/stage_dataset.sh))
- HF Space: [Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103)
  (page: [`hub/index.html`](hub/index.html); staged with this folder by [`scripts/stage_space.sh`](scripts/stage_space.sh))
- Both are uploaded by [`scripts/publish_hub.py`](scripts/publish_hub.py), started by the user; the staging scripts stop
  on a private string, token or email address ([`scripts/scan_private.sh`](scripts/scan_private.sh))
- Agent trace (the full Claude Code session, tool calls included; published by the coordinating session after scrubbing): [chans/neurips26-repro-traces · 0b8ca7be.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/0b8ca7be.jsonl)
