# Latent Q-Barrier Shielding for Safe In-Context Reinforcement Learning

- arXiv: https://arxiv.org/abs/2605.25267v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.25267
- Authors: Minjae Kwon, Amir Moeini, Shangtong Zhang, Lu Feng
- Status: **in progress** (timing)
- Agent: Claude Code
- Compute: Develop and time locally; official runs on Modal

## Claim (from the hackathon claim list)

> On OOD SafeDarkRoom test tasks, shielding the SCARED policy with the soft Q-Barrier raises mean per-episode return over in-context adaptation from 0.62 to 0.90 (+46%) while lowering mean per-episode cost from 1.66 to 0.87 (−47%), with no test-time parameter updates.

Source in the paper: Figure 1 (SafeDarkRoom panels), page 7

## Reproduction details (from the claim list)

- **Metric**: Per-episode return (higher is better) and per-episode cost (lower is better), averaged over in-context episodes and over 100 OOD evaluation tasks; shaded regions in the figure are standard error of the mean over the 100 tasks (not over training seeds; no training-seed variation is reported)
- **Compared against**: SCARED + soft Q-Barrier shield vs. SCARED alone (same base-policy training pipeline and schedule); Safe AD, MAML with penalty and Safe Meta are also plotted
- **The claim is falsified if**: Retraining SCARED and SCARED + Q-Barrier on SafeDarkRoom and evaluating on 100 edge-oriented OOD tasks, the shielded agent does not achieve both higher mean return and lower mean cost than SCARED (e.g. return gain under ~0.1 or cost not lower), or the gap reverses across training seeds.
- **Author code**: https://github.com/kmj1122/q-barrier (pinned at commit 622d9b9c6c7a0731f7ee44d6b72873eb38404930)
- **Compute the authors report**: Experiments use A100 80 GB or H100 80 GB; SafeDarkRoom pretraining uses 3,000 epochs with shield-supporting modules trained jointly. Selected wall-clock duration is unknown.

## What the author repo provides (commit 622d9b9)

- `crl2_darkroom.py` + `crl2_darkroom_config.yaml`: training. `use_shield=true` trains SCARED + Q-Barrier
  (`ShieldedAMAGOAgent`: world-model / alignment losses trained jointly, soft shield also active
  during data collection); `use_shield=false` trains plain SCARED (`AMAGOAgent` with the
  fixed-multiplier Lagrangian cost critic). Same script, same schedule otherwise.
- Training schedule in the config: 250 training goals (one parallel actor each), 1,500 env steps
  per actor per epoch (one 50-episode context), 1,000 gradient steps per epoch (batch 32,
  sequence 1,500), `epochs: 10000` in the file; the paper says 3,000 epochs.
- `test_crl2_darkroom.py` + `pretrained/darkroom.yaml`: evaluation on 100 test goals, 150,000 steps
  per actor (≈100 contexts per goal), cost maps drawn with `radial_alpha=+0.5` (hazards near the
  edges) instead of the training `-0.5` (hazards near the center).
- `pretrained/darkroom.pt`: the **shielded** policy only, epoch 2,100 of a seed-42 run
  (`manifest.json`). **No SCARED checkpoint is released**, so the baseline must be retrained.
- `data/figures/RQ1_aggregated_plot_values.csv`: the plotted curves. Averaging the 50 in-context
  episodes reproduces the claim exactly: SCARED return 0.617 / cost 1.656, Q-Barrier 0.900 / 0.874.

Observations from reading the code (not deviations):

- "OOD" means the cost-map distribution only. With the eval config (`num_train_goals: 1`), 85 of the
  100 test goals are also among the 250 training goals.
- The figure labels the environment `DarkRoomCMDP-v0`; the code registers `DarkRoomHard-v0`.
- The figure's DarkRoom values are ~10x the raw per-episode reward/cost (reward is 0.1 at the goal
  and the inner episode ends there, so raw return ≤ 0.1; the plotted first-episode cost 4.995
  exceeds the raw maximum of 30 steps x 0.1 = 3.0). AMAGO's default `reward_multiplier` is 10.
  To be confirmed by evaluating the released checkpoint.
- The eval preset uses `fixed_lagrangian_multiplier: 3.0` (training: 2) and no uncertainty term
  (training config: `shield_uncertainty_mode: std`, kappa 1). The multiplier only enters the loss;
  the uncertainty term changes action selection, so the released eval differs from the training-time
  shield in that respect.
- In DarkRoom the cost budget (0.1–1.5) is not reset between the 50 inner episodes (author default).

## Plan

- [x] Clone the author repo at the pinned commit; build the SafeDarkRoom pipeline
      (`env/setup.sh`, DarkRoom-only subset of the author pins; author DarkRoom tests pass: 56 passed).
- [ ] Timing (local probes T1–T3, then a short Modal probe M1 after approval) and cost estimate;
      see *Timing and cost* below.
- [ ] Sanity check, local: evaluate the released shielded checkpoint on the 100 OOD tasks and compare
      with the plotted 0.90 / 0.87 (also fixes the x10 scale question). Same checkpoint with the shield
      switched off at test time, as a cheap ablation (this is *not* the claim's SCARED baseline).
- [ ] Retrain SCARED and SCARED + Q-Barrier with the same schedule, several training seeds; evaluate
      each on the 100 OOD tasks (return and cost per in-context episode). Scale to be agreed after
      the cost estimate.
- [ ] Verdict against the falsification rule (both higher return and lower cost, return gain ≥ ~0.1,
      no reversal across seeds).

## Timing and cost

### What happened so far

Two uncapped local timing runs (shielded agent, author config) were killed by the kernel OOM
killer at the first gradient step (`logs/timing_0{1,2}_shield_OOM_at_first_train_step.log`).
The local GPU shares one ~120 GiB pool with the CPU. During collection the process already held
~63 GB of CUDA memory, and the first update pushed the machine out of memory. In the first run the
killed processes were `torch.compile` worker subprocesses; in the second, the main process.

Measured before the OOM (shielded agent, 250 actors, sync envs, uncapped):

| Phase | Local time | Notes |
|---|---|---|
| Collection, 1 epoch (250 actors x 1,500 steps) | 1:45 – 2:29 per epoch (6 epochs) | CPU-bound: GPU at ~9 %, one core at 100 % |
| Gradient step (batch 32 x 1,500) | not measured (OOM) | |

### Why the update is large

`flash_attn` is not installed (it is optional in the author requirements), so AMAGO falls back to
`VanillaAttention`, which materializes the full attention matrix in fp32. Each score tensor at batch 32
is 32 x 8 heads x 1,500 x 1,500 x 4 B = 2.3 GB, and the forward pass keeps several such tensors per
layer (3 layers). The shielded agent runs the trajectory encoder a second time for its auxiliary
losses, so its update roughly doubles that. Rough estimate: 20–35 GB per update for SCARED and
40–65 GB for SCARED + Q-Barrier at batch 32. This is sized for the 80 GB GPUs the authors used, so
under the repo rules **the full-batch update is measured on Modal, not locally**.

### Timing plan (local probes follow the repo's Local GPU memory rules)

Every local probe runs through `scripts/local_launch.sh`. Each job gets its own systemd user unit,
a 40 GiB CUDA cap (`tools/gpu_cap.py`), a 24 GiB host-RAM cap (`MemoryMax`, no swap), and in-process
`torch.compile` (`TORCHINDUCTOR_COMPILE_THREADS=1`). A watchdog logs memory every 5 s to
`<log>.mem.csv` and stops the unit if `MemAvailable` falls below 20 GiB. The launcher refuses to start
unless 84 GiB is free. Probes run one at a time, and the plan stops at the first OOM error to reassess.
Author code is unchanged; the probes only use Hydra overrides.

| Probe | What | Overrides (author config otherwise) | Expected length |
|---|---|---|---|
| T0 ✅ | Tooling check: unit + cap + Hydra via `runpy` | `--cfg job` | seconds (done, exit 0) |
| T1 | Collection time and memory under the cap, both methods | `epochs=1 start_learning_at_epoch=2` (collect only), 250 actors | ~2–3 min per method |
| T2 | Gradient-step time and peak memory at reduced batch, both methods | `num_train_goals=20 epochs=1 start_learning_at_epoch=1 train_batches_per_epoch=150 batch_size=8`, then `batch_size=16` if T2@8 peaks below ~20 GB | ~3–5 min per run |
| T3 | Evaluation time of the released checkpoint, shield on and off | `pretrained/darkroom.yaml`, `val_timesteps_per_epoch=3000` (2 contexts per test goal), 100 actors | ~2–5 min per run |
| M1 (Modal, needs approval) | Full-batch timing on the authors' GPU class, both methods | author config, `epochs=1 start_learning_at_epoch=1 train_batches_per_epoch=200` on an 80 GB GPU (H100) | ~10–15 min, est. < $3 |

From T1–T3 we get collection time per epoch, how the update time and memory scale with batch size
(extrapolated to 32), and evaluation time. M1 replaces the extrapolation with a measurement and also
times collection on Modal's x86 CPUs. The cost estimate for the full runs is written here after M1;
both Modal steps (M1 and the main runs) are approved separately.

Already clear: collection alone is ~2 min per epoch locally, i.e. ~100 h for 3,000 epochs per run,
before any gradient steps. The full schedule (2 methods x several seeds x 3,000 epochs) will likely
need a reduced scale, faster collection or both. The options will be listed with their costs after M1.

## Deviations from the paper

_None yet._

## Results

| Quantity | Paper | Ours | Notes |
|---|---|---|---|

## Verdict

_Pending_ (verified / falsified / inconclusive, with a short reason)

## Artifacts

- Run script: _TBD_
- Environment: _TBD_
- Logs: `logs/`
- Agent trace: _TBD (Hub dataset)_
- HF Space: _TBD_
