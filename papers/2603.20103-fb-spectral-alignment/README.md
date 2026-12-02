# Spectral Alignment in Forward–Backward Representations via Temporal Abstraction

- arXiv: https://arxiv.org/abs/2603.20103v5
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2603.20103
- Authors: Seyed Mahdi Basiri Azad, Jasper Hoffmann, Iman Nematollahi, Hao Zhu, Abhinav Valada, Joschka Boedecker
- Status: **timing done (partly on a shared GPU), waiting for the user's decision on how to run the sweep**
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
- [x] Timing runs, 1 and 4 runs side by side ([Timing and cost](#timing-and-cost)); other GPU jobs shared the
      GPU for most of them, so a clean k = 1 timing and the MPS timing are still open.
- [ ] Group A, core: k = 1 and k = 10 at γ = 0.95, d = 100, 5 seeds each (10 runs).
- [ ] Falsification rule on group A, reported before B and C start.
- [ ] Group B: k = 1, d ∈ {25, 400}, γ = 0.95, 5 seeds each (10 runs).
- [ ] Group C: k = 1, γ ∈ {0.9, 0.99, 0.999}, d = 100, 5 seeds each (15 runs).
- [ ] Evaluate every run on `model_top_1.zip` and `last_1000000.zip` (50 episodes each); tables, figure, verdict.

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
| `n1_k1` | 1 | 1 | 43.1 ms | 10 | 12.3 h | 2 other GPU jobs for the second half |
| `n4` | 4 | 1 and 10 | 87–88 ms each | 22–24 (k=1), 3–4 (k=10) | ~25 h each | another GPU job for most of the window |
| `n8` | 8 | 1 and 10 | — | — | — | stopped by us after 1 min: another long GPU job started |

What the numbers say:

- **A run is launch- and sync-bound, not compute-bound.** Each run holds one CPU core at 96–100%, about
  1.8 GiB RSS and 0.4 GiB GPU memory, while the GPU is about half busy. The training step syncs with the GPU
  many times (one `.item()` per parameter in `grad_norm`, eleven logged losses), so a step costs about 12 ms
  regardless of the small batch.
- **Sharing the GPU without MPS costs throughput instead of adding it.** The k = 1 run slowed from the
  k = 10-like rate to 43 ms per step once two other processes shared the GPU, and four runs side by side ran at
  87 ms per step each (22 ms per step in aggregate, against 12 ms for one run alone). Most of that window was
  also shared with another GPU job, so these are not clean numbers, but neither shows any gain from parallel runs:
  without MPS, the GPU time-slices between CUDA contexts. `run.sh` now has an opt-in private NVIDIA MPS server
  (`./run.sh mps-start`, `MPS=1`; only our processes connect to it), which lets kernels of several runs share
  the GPU; it is not measured yet (`scripts/timing.sh n1_k1 n4_mps n8_mps`, about 30 min on a free GPU).
- RAM is not a constraint: 1.8 GiB per run, so 8 runs need about 15 GiB.

Projected wall time, assuming k = 1 alone runs like k = 10 alone (same network and batch; fewer physics
steps per agent step but a 10 s instead of 2 s validation, so about 3.6 h):

| Plan | Group A (10 runs) | Group B (10 runs) | Group C (15 runs) | All 35 |
|---|---|---|---|---|
| Local GPU, one run at a time, GPU otherwise free | ~35 h | ~36 h | ~54 h | **~125 h (5.2 days)** |
| Local GPU, one at a time, sharing it with another GPU job (43 ms per step measured) | ~5 days | ~5 days | ~8 days | ~18 days |
| Local GPU with MPS, if 4 runs side by side keep the single-run speed (not measured) | ~10 h | ~10 h | ~15 h | ~1.5 days |
| 8-GPU node, one run per GPU, if one run per GPU takes ~3.5 h (not measured on x86) | ~7 h (2 waves) | — | — | ~18 h (5 waves) |
| 8-GPU node with MPS, 4–5 runs per GPU (not measured) | — | — | — | ~4–5 h (1 wave) |

`./run.sh queue -j N --gpus 0,1,...,7 $(./run.sh runs A B C)` starts any subset of runs with GPUs assigned
round-robin (or per run as `K:GAMMA:ZDIM:SEED@GPU`), as `systemd-run` units or, where systemd is not available,
background jobs (`LAUNCH=bg`). No paid compute has been used.

**Decision (user):** run the sweep on a rented 8-GPU node rather than on the shared local GPU.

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

## Results

| Quantity | Paper | Ours | Notes |
|---|---|---|---|

## Verdict

_Pending_ (verified / falsified / inconclusive, with a short reason)

## Artifacts

- Run script: [`run.sh`](run.sh) (`./run.sh all`; see its header for subsets and GPU indices)
- Environment: [`env/`](env/)
- Logs: [`logs/`](logs/) (`train/`, `eval/`, `timing/`)
- Agent trace: _TBD (Hub dataset)_
- HF Space: _TBD_
