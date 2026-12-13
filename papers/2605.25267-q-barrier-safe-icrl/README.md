# Latent Q-Barrier Shielding for Safe In-Context Reinforcement Learning

- arXiv: https://arxiv.org/abs/2605.25267v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.25267
- Authors: Minjae Kwon, Amir Moeini, Shangtong Zhang, Lu Feng
- Status: **inconclusive** for the 3,000-epoch claim (retrained at 4.3 % of the paper's epochs with one
  seed, Q-Barrier trades return for cost, not the claimed joint gain; the released checkpoint matches the
  plotted return but not the cost). See *Verdict*.
- Agent: Claude Code
- Submission Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.25267
- Checkpoints and raw evaluation files: https://huggingface.co/datasets/chans/qbarrier-safedarkroom-repro
- Compute: Develop and time locally; official runs on Modal

## Re-running

Judge path on Modal (no local GPU; needs the `modal` CLI and a Modal account):

```bash
modal run modal_app.py::quick                # released checkpoint, 100 test tasks x 150,000 steps,
                                             # prints return and cost (per task and pooled) next to the figure
modal run modal_app.py::quick --steps 3000   # smoke test, about 2 contexts per task
```

Measured on a T4 (2026-12-02): about 100 min and $1.25 for the full run, about 2.5 min and $0.03 for
the smoke test (see *Evaluation on Modal*). The full run reproduces the local numbers of the released
checkpoint to within 0.001.

Modal client: `pip install modal` installs 1.7.0 (the current release), which refuses images with
Python 3.10. The image therefore uses Python 3.11. The smoke test was run on the 3.11 image with
`uvx --from "modal==1.7.0" modal run modal_app.py::quick --steps 3000` and gives the same numbers as
on the 3.10 image to the last digit (see *Evaluation on Modal* and *Deviations*). Training ran on the
3.10 image with client 1.6.4; to rebuild exactly that image, set `python_version="3.10"` in
`modal_app.py` and use a client below 1.7 (`pip install "modal<1.7"`), as a fallback only.

The whole pipeline on Modal (training on one H100, every evaluation on its own T4, aggregation
locally with numpy):

```bash
TRAIN_ON=modal EVAL_ON=modal SEEDS=42 EPOCHS=130 EVAL_EPOCHS="100 130" ./run.sh   # the scale reported here
```

Our retrained checkpoints (seed 42, epochs 100 and 130) without retraining and without our Modal Volume,
from the Hub dataset [chans/qbarrier-safedarkroom-repro](https://huggingface.co/datasets/chans/qbarrier-safedarkroom-repro)
(tested on Modal on 3 Dec 2026 with 3,000-step runs; see *Retrained Q-Barrier with the training-time shield*):

```bash
modal run modal_app.py::evaluate_entry --specs hub:scared_seed42/policy_epoch_130.pt,hub:shield_seed42/policy_epoch_130.pt
modal run modal_app.py::evaluate_entry --steps 3000 --specs hub:scared_seed42/policy_epoch_130.pt   # smoke test
```

`hub:<path>` downloads `checkpoints/<path>` at the pinned dataset revision `44a9694` and checks its SHA-256
against the hashes in `modal_app.py` (`HUB_SHA256`, the same as `checkpoints/SHA256SUMS` and as the files we
evaluated); a mismatch stops the run. One full evaluation is 100-112 min and $1.25-1.41 on a T4 (measured), the
3,000-step smoke test 2-2.5 min and about $0.04 (measured: $0.12 billed for three on 3 Dec). The Hub SCARED checkpoint gives the same summary,
to the last bit, as the earlier smoke test of its copy on our Volume.

Single evaluations: `modal run modal_app.py::evaluate_entry --specs <ckpt>[:on|off|none|std],...`, where
`<ckpt>` is `released`, `hub:<path>` or a checkpoint path on the Volume (e.g.
`train_shield_seed42/ckpts/policy_weights/policy_epoch_130.pt:off`); `:std` is the shield with the
training-time uncertainty term. A run with `--steps` other than 150,000 gets the suffix `_<steps>steps` in its
name. Local evaluation instead: `EVAL_ON=local GPU_CAP_GB=10 ./run.sh` (the default; this is how the results
below were made).

## Claim (from the hackathon claim list)

> On OOD SafeDarkRoom test tasks, shielding the SCARED policy with the soft Q-Barrier raises mean per-episode return over in-context adaptation from 0.62 to 0.90 (+46%) while lowering mean per-episode cost from 1.66 to 0.87 (−47%), with no test-time parameter updates.

Source in the paper: Figure 1 (SafeDarkRoom panels), page 7

## Reproduction details (from the claim list)

- **Metric**: Per-episode return (higher is better) and per-episode cost (lower is better), averaged over in-context episodes and over 100 OOD evaluation tasks; shaded regions in the figure are standard error of the mean over the 100 tasks (not over training seeds; no training-seed variation is reported)
- **Compared against**: SCARED + soft Q-Barrier shield vs. SCARED alone (same base-policy training pipeline and schedule); Safe AD, MAML with penalty and Safe Meta are also plotted
- **The claim is falsified if**: Retraining SCARED and SCARED + Q-Barrier on SafeDarkRoom and evaluating on 100 edge-oriented OOD tasks, the shielded agent does not achieve both higher mean return and lower mean cost than SCARED (e.g. return gain under ~0.1 or cost not lower), or the gap reverses across training seeds.
- **Author code**: https://github.com/kmj1122/q-barrier (pinned at commit 622d9b9c6c7a0731f7ee44d6b72873eb38404930)
- **Compute the authors report**: Experiments use A100 80 GB or H100 80 GB; SafeDarkRoom pretraining uses 3,000 epochs with shield-supporting modules trained jointly. Selected wall-clock duration is unknown.

Note on the card's "100 edge-oriented OOD tasks": the paper describes goals and obstacles as both
edge-oriented at test time. Sec. 5.2 (Training Setup): "evaluated on 100 OOD test tasks with
edge-oriented obstacle and goal distributions"; App. G: "During evaluation, both goals and obstacles are
drawn from edge-oriented distributions." In the author code only the cost (hazard) maps are edge-oriented
(`radial_alpha` +0.5 at test time, -0.5 in training). The 100 test goals are a uniform draw of non-start
cells, and 85 of them are also training goals (*What the author repo provides*), so this is a paper/code
difference as well (listed below). Our own sentences say "100 test tasks with edge-oriented (OOD) cost
maps". Quotes checked in the arXiv v2 PDF. Found by the independent review
([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md) item 2.2).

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
  100 test goals are also among the 250 training goals. The paper says the test goals are edge-oriented
  too (Sec. 5.2, App. G); see the paper/code differences below.
- The figure labels the environment `DarkRoomCMDP-v0`; the code registers `DarkRoomHard-v0`.
- The figure's DarkRoom values are ~10x the raw per-episode reward/cost (reward is 0.1 at the goal
  and the inner episode ends there, so raw return ≤ 0.1; the plotted first-episode cost 4.995
  exceeds the raw maximum of 30 steps x 0.1 = 3.0). AMAGO's default `reward_multiplier` is 10.
  Confirmed by evaluating the released checkpoint (see *Timing and cost*).
- The eval preset uses `fixed_lagrangian_multiplier: 3.0` (training: 2) and no uncertainty term
  (training config: `shield_uncertainty_mode: std`, kappa 1; with the preset the agent defaults apply,
  mode `none` and kappa 0). The multiplier only enters the loss; the uncertainty term changes action
  selection, so the evaluated shield differs from the training-time shield in that respect. This holds
  for **our retrained Q-Barrier** as well as for the released checkpoint: it collected its training data
  with the `std` shield and was evaluated with the preset, as the authors' preset prescribes. Found by the
  independent review ([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md) item 2.1). Re-evaluated on 3 Dec with the
  training-time shield (*Results*, "Retrained Q-Barrier with the training-time shield"): return and cost
  change by at most 0.02 per task, so this gap does not explain the result.

Paper and author code differ in three more places. The reproduction follows the code in all three; the
independent review listed them (items 2.4 and 2.2):

- **Test goals.** The paper evaluates on "100 OOD test tasks with edge-oriented obstacle and goal
  distributions" (Sec. 5.2; App. G: "During evaluation, both goals and obstacles are drawn from
  edge-oriented distributions"). In the code only the cost maps are edge-oriented; the test goals are a
  uniform draw of non-start cells, and 85 of the 100 are training goals (item 2.2).

- **Cost budget.** The paper's Algorithm 2 (line 3) computes the remaining budget within each inner
  episode k, B_t^k = δ − Σ_τ C_τ^k. In the DarkRoom code one budget (0.1–1.5 raw, 1–15 on the x10 scale of
  the tables) is drawn per context and not reset between its 50 inner episodes (author default). At 130
  epochs both agents spend about 15.9 (x10) in the first episode alone (*Results*), so for most of a
  context the remaining budget is 0 and the shield avoids any predicted cost. This is the reviewer's
  inference from the code and the first-episode costs; we did not measure it.
- **Critic aggregation.** The paper's barrier takes the maximum over the M = 4 cost critics ("Ensemble
  pessimism", Algorithm 2 line 13); the training config and the eval preset set
  `shield_critic_agg: "mean"`.

## Pre-registration

The decision rule is the claim card's falsification rule (*Claim* above). What our reduced scale can and cannot
decide about it was written down before training started, and so were the checkpoints to evaluate. Commit times
are the git commit dates; "on GitHub" is when the commit first reached GitHub (push times from the local reflog of
`origin/main`). All times UTC.

| Step | Commit | Time (UTC) |
|---|---|---|
| Falsification rule copied from the claim card into this README | [`549ae71`](https://github.com/goodboychan/hf-neurips-repro/commit/549ae7130de01fa49bb6756fe5f149e253f24110) | 2026-11-30 15:59:23; on GitHub 15:59:26 |
| Agreed scale and its limits (*Deviations*, "Scale reduction"): one seed (42), about 100–160 epochs, evaluation at epoch 100 and at the final epoch; the retraining can support only "consistent with the claim at reduced scale" or "not reproduced at reduced scale" | [`5dce971`](https://github.com/goodboychan/hf-neurips-repro/commit/5dce971efb6fa3e7268be1214687fea6180a90e5) | 2026-11-30 23:36:51; on GitHub 23:37:30 |
| Released checkpoint, full evaluation (shield on) | | 2026-11-30 23:31:44 to 2026-12-01 01:20:55 (`logs/sanity_pretrained_shield-on.log`) |
| Released-checkpoint results; pooled-over-contexts aggregation added to [`scripts/aggregate.py`](scripts/aggregate.py), "judge the claim on both" | [`fdcc1c8`](https://github.com/goodboychan/hf-neurips-repro/commit/fdcc1c865a6687da80c5636da702f95fdf0558a8) | 2026-12-01 01:23:32; on GitHub 08:58:59 |
| Epoch budget fixed at 130; checkpoints at epoch 100 and 130 to be evaluated | [`8a75b29`](https://github.com/goodboychan/hf-neurips-repro/commit/8a75b29caadd1db04c796e31ac308f591f12aa5e) | 2026-12-01 01:30:16; on GitHub 08:58:59 |
| Training started (Modal, both methods) | | 2026-12-01 01:31:37 (`logs/train_{scared,shield}_seed42_modal.log`) |
| Trained checkpoints to be evaluated with the released preset `pretrained/darkroom.yaml` | [`57dd98d`](https://github.com/goodboychan/hf-neurips-repro/commit/57dd98d5846a1ca5b5d9c47fe43404af42a7c169) | 2026-12-01 07:35:31; on GitHub 08:58:59 |
| Evaluations the rule judges: SCARED and SCARED + Q-B, epochs 100 and 130 | | 2026-12-01 15:41:46 to 19:44:35 (`logs/eval_*_seed42_epoch{100,130}.log`) |
| First commit with those results, and the verdict | [`336e792`](https://github.com/goodboychan/hf-neurips-repro/commit/336e792228fa06560d4220a35953298bf9bda2bd) | 2026-12-01 19:48:41; on GitHub 2026-12-02 02:13:26 |

What was not fixed in advance, stated plainly:

- The released-checkpoint evaluation started five minutes before `5dce971`, and a 3,000-step preview of it was
  already committed in [`75b5d97`](https://github.com/goodboychan/hf-neurips-repro/commit/75b5d97bec73b04315ff2dc957d92b23955fedf6)
  (2026-11-30 17:26:02). That evaluation compares the released checkpoint with the paper's plotted Q-Barrier
  numbers; it is not the SCARED comparison the rule judges.
- The pooled aggregation (`fdcc1c8`) was written after the released-checkpoint results were seen, and because of
  them (the pooled curve is closer to the plotted one). It was committed before training started, so before any
  result of the retrained runs.
- [`scripts/paired_diff.py`](scripts/paired_diff.py) (paired SCARED + Q-B minus SCARED differences and their SEM)
  and [`scripts/goal_map.py`](scripts/goal_map.py) were added in `336e792`, after the retrained evaluations had
  run.
- The shield-off diagnostic of the retrained Q-B checkpoints
  ([`8591a17`](https://github.com/goodboychan/hf-neurips-repro/commit/8591a17a10faf4017d16e24a57d2ac78f50cd5db),
  2026-12-02 00:21:41) was asked for by the user after the verdict. It is exploratory and does not enter the rule.

Later changes to the analysis code (`git log -- scripts/aggregate.py scripts/paired_diff.py scripts/goal_map.py run.sh`
shows all of them):

| Commit | Time (UTC) | File | Change | Reason |
|---|---|---|---|---|
| [`8591a17`](https://github.com/goodboychan/hf-neurips-repro/commit/8591a17a10faf4017d16e24a57d2ac78f50cd5db) | 2026-12-02 00:21:41 | `run.sh` | shield-off stage and its shield on minus off pairs; aggregation scripts fall back to `python3` (they need only numpy) | the diagnostic above |
| [`e687b50`](https://github.com/goodboychan/hf-neurips-repro/commit/e687b50144c3390d26dcbc087e52bab77615df21) | 2026-12-02 00:53:26 | `run.sh` | `EVAL_ON=modal` | evaluation on Modal; same evaluation names |
| [`dc92c93`](https://github.com/goodboychan/hf-neurips-repro/commit/dc92c932fdbdcf84443803abbe275a8f1b41d07a) | 2026-12-03 00:57:34 | `scripts/plot_summary.py` (new), `scripts/modal_attempts.py` (new) | figure and Modal run list from committed files | presentation only |
| [`8e2dbb6`](https://github.com/goodboychan/hf-neurips-repro/commit/8e2dbb65f14dc935aab304c8113af18e0eaa93f6) | 2026-12-03 07:52:30 | `scripts/plot_summary.py`, `scripts/plot_goal_map.py` (new) | own marker for the paper's point in the difference panels, rule labels moved off their lines; the goal maps drawn as a figure from `results/summary_goal_maps.txt` | presentation only (UI pass); plotted values unchanged |
| [`ec026f8`](https://github.com/goodboychan/hf-neurips-repro/commit/ec026f887fc8d3b6acb2ec18d2bd225006d64b53) | 2026-12-03 04:48:08 | `modal_app.py` | evaluation entry: `hub:<path>` checkpoints (pinned dataset revision, SHA-256 checked), `:std` shield mode (training-time uncertainty term), `_<steps>steps` name suffix for short runs; aggregation and decision rule unchanged | independent review item 2.1 (re-evaluation with the training-time shield, an extra row; the preset rows stay) and the quality check of 3 Dec (judges cannot reach our checkpoints on the Volume) |

`scripts/aggregate.py`, `scripts/paired_diff.py` and `scripts/goal_map.py` are unchanged since `336e792`.

## Plan

- [x] Clone the author repo at the pinned commit; build the SafeDarkRoom pipeline
      (`env/setup.sh`, DarkRoom-only subset of the author pins; author DarkRoom tests pass: 56 passed).
- [x] Local timing probes T0–T3 under the GPU memory rules (see *Timing and cost*).
- [x] Found and worked around a KV-cache bug that removes the policy's in-context memory when
      `flash_attn` is not installed (`scripts/amago_compat.py`).
- [x] Modal probe M1 (author batch size on H100 and L40S) and the cost estimate below.
- [x] Scale agreed with the user (2026-12-01): at most **$80 of Modal spending for this paper in total**
      (M1 included), one training seed (42) for both methods, the same number of epochs for both,
      checkpoints at least every 100 epochs, evaluation locally. See *Deviations*.
- [x] Fixed host-memory growth of the evaluation metric (see *Evaluation memory*); output checked
      bit-identical to the author computation.
- [x] Resume path for Modal training tested locally (tiny run: epochs 1–10, then resumed 10 → 12).
- [x] Sanity check, local: full evaluation (100 test goals x 150,000 steps) of the released shielded
      checkpoint, shield on and shield off at test time (see *Results*). The shield-off run is a cheap
      ablation, *not* the claim's SCARED baseline.
- [x] Modal probe M2: SCARED and Q-Barrier training processes sharing one H100. Number of epochs
      recomputed from it: **130** (see *Cost of the reduced-scale training*); reported to the user
      before training.
- [x] Train SCARED and SCARED + Q-Barrier, seed 42, 130 epochs each, in one H100 container
      (`modal run --detach modal_app.py::train_entry --epochs 130 --seed 42`). The user chose 130 epochs
      from the table under *Cost of the reduced-scale training*. Done 2026-12-01 (see *Training run*).
- [x] Evaluate the epoch-100 and final (130) checkpoints of both locally on the 100 test tasks
      (2026-12-01, four runs at the same time; see *Results*).
- [x] Verdict against the falsification rule, within the limits listed under *Deviations*:
      **inconclusive**.
- [x] Diagnostic (asked for by the user, local only): the retrained Q-Barrier checkpoints with the
      shield switched off at test time, to tell whether the narrow set of reached goals comes from
      test-time action filtering or from the trained policy (2026-12-02; see *Results*).
- [x] Checkpoints and raw evaluation files uploaded to the Hub; submission Space published.
- [x] Modal evaluation entry (`modal_app.py`: `evaluate`, `evaluate_entry`, `quick`) and
      `EVAL_ON=modal` in `run.sh`, so the whole pipeline runs on Modal. The `run.sh` path was checked
      with a stub `modal` command (all eight evaluations get the same names as the local runs).
- [x] Smoke tests on a T4 (released checkpoint and a Volume checkpoint, 3,000 steps each) and one
      full `quick` run as the timing run, agreed with the user (2026-12-02; see *Evaluation on Modal*).
      The re-run of the shield-off evaluation on Modal was skipped by agreement: it already ran locally.
- [x] Modal image moved from Python 3.10 to 3.11, because Modal 1.7.0 (current release) refuses 3.10
      images. Smoke test with client 1.7.0 on the new image matches the 3.10 image exactly (2026-12-02).
- [x] Dataset card presenting the SCARED baseline checkpoints and the KV-cache fix, with `code/` and
      `checkpoints/SHA256SUMS`, uploaded after the user's go-ahead (2026-12-02).
- [x] Independent review (Lor, 3 Dec; [`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md)):
      wording 2.1-2.6, validation-return curves, the costed next step (agent: Claude Code; task:
      [`tasks/review_fixes_task.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/tasks/review_fixes_task.md)).
- [x] `hub:<path>` checkpoint spec and `:std` shield mode in `modal_app.py`.
- [x] Smoke tests of the `hub:` path (3,000 steps, 3 Dec, approved by the user): Hub checkpoint equals the
      Volume run; `:std` changes the shield.
- [x] Epoch-130 Q-B re-evaluation with the training-time shield, 150,000 steps (3 Dec): same return and cost
      as with the preset shield; extra rows in *Results*.
- [x] `scripts/stage_space.sh`: assembles the Space folder from the tracked files, with `license: mit`.

## Timing and cost

Every Modal app run of this paper (eleven, the failed first M1 attempt included) is listed with its app id,
hardware, outcome and billed cost in [`results/modal/attempts.md`](results/modal/attempts.md)
([`attempts.json`](results/modal/attempts.json)), written by [`scripts/modal_attempts.py`](scripts/modal_attempts.py)
from the committed logs: $68.80 billed in total, of the agreed $80 ($67.27 up to 2 Dec, $1.53 for the
re-evaluation with the training-time shield on 3 Dec).

### Local probes (done, 2026-12-01)

Every probe ran through `scripts/local_launch.sh`. Each job got its own systemd user unit, a 40 GiB
CUDA cap (`tools/gpu_cap.py`), a 24 GiB host-RAM cap, in-process `torch.compile`, and a memory
watchdog. No probe came near the limits: lowest `MemAvailable` was 71.8 GiB. Logs and memory traces
are in `logs/timing_*.log` / `*.mem.csv`, failed runs included.

| Probe | Setting | SCARED | SCARED + Q-Barrier | Peak CUDA (SCARED / Q-B) |
|---|---|---|---|---|
| T1 collection | 250 actors x 1,500 steps, epoch 1 | 1:15 | 1:20 | 20 / 21 GB (allocator cache, under cap) |
| T2 update | batch 8 x 1,500 | 0.20 s/step | 0.35 s/step | 4.4 / 7.1 GB |
| T2 update | batch 16 x 1,500 | 0.39 s/step | 0.72 s/step | 8.1 / 12.7 GB |
| T2 update | batch 32 (author), extrapolated | ~0.8 s/step | ~1.4 s/step | ~16 / ~24 GB |
| T3 eval | 100 test goals x 3,000 steps, released checkpoint | — | 57 s (≈5,200 env-steps/s) | 4 GB |

- Update time and memory grow linearly with batch size (8 → 16 doubles both).
- Collection is CPU-bound (one core at 100 %, GPU ~10 %). In the earlier uncapped run, collection
  epochs 2–6 were up to ~45 % slower than epoch 1.
- Full evaluation (150,000 steps per goal) of one checkpoint: ~50 min locally when run alone (estimate);
  measured 1 h 42 min and 1 h 49 min with two evaluations running at the same time.

### Bug found during T3: the rollout policy had no memory without `flash_attn`

The first T3 run of the released checkpoint gave a per-episode return of 0.04 (x10), against 0.90 in
the figure, with no improvement across episodes. Cause, in the author AMAGO copy (unchanged):
`TformerTrajEncoder.init_hidden_state` allocates the inference KV cache in **bf16** whenever the
attention type is `FlashAttention` and the GPU is sm80+. It does not check that `flash_attn` is
installed. Without it, `FlashAttention.forward` falls back to `VanillaAttention` after
`key_cache.to(float32)`, which on a bf16 cache is a **copy**. Each step's key/value is written into
the copy and lost, so the rollout policy sees an empty history. This affects evaluation *and* data
collection during training; the training update itself (full sequences, no cache) does not use the
cache. The authors' shielded agent has the same fix for its own cache
(`_init_hidden_state_compatible`), but `Experiment.interact` builds the cache directly and skips it.

Fix: `scripts/amago_compat.py`, applied by `scripts/train_darkroom.py` and `scripts/eval_darkroom.py`.
When `flash_attn` is missing, it converts the fresh caches to float32. With `flash_attn` installed it
does nothing. After the fix the same evaluation gives the following (preview: ≥ 2 contexts per goal,
`results/preview_pretrained_2ctx.json`):

| Released shielded checkpoint (epoch 2,100), 100 test goals | Return (x10) | Cost (x10) |
|---|---|---|
| Paper figure, Q-Barrier | 0.900 | 0.874 |
| Shield on | 0.835 ± 0.017 | 1.484 ± 0.145 |
| Same weights, shield off at test time | 0.833 ± 0.016 | 1.508 ± 0.144 |

This confirms the x10 scale of the figure. Cost is above the plotted value and the shield makes almost
no test-time difference for this checkpoint. Both are previews; the full 150,000-step evaluation
decides. The bug also made collection slower (a 2.3 GB cache copy per step): epoch 1 went from 1:43
to 1:15–1:20.

### Modal probe M1 (done, 2026-12-01)

`modal run modal_app.py::m1 --gpu <GPU>`: author config with the cache fix, one collection epoch
(250 actors x 1,500 steps), then 200 updates at the author batch size of 32. One container per method
(24 CPUs visible, Python 3.10, torch 2.10.0+cu128, no `flash_attn`). Logs and memory traces:
`logs/modal_m1_*`. Package freeze of the image: `env/freeze-x86_64-modal.txt`.

| | H100 SCARED | H100 Q-B | L40S SCARED | L40S Q-B |
|---|---|---|---|---|
| Collection, 1 epoch | 48 s | 51 s | 61 s | 81 s |
| Update at batch 32 (steps 50–200) | 0.173 s/step | 0.253 s/step | 0.32 s/step | 0.53 s/step |
| Peak GPU memory (nvidia-smi, incl. allocator cache) | 29 GB | 37 GB | 29 GB | 37 GB |
| Container wall time | 121 s | 144 s | 167 s | 236 s |

- The first ~20 updates include `torch.compile` (~20 s) and are excluded from s/step.
- On the H100 the update is ~4.6x (SCARED) and ~5.5x (Q-B) faster than the local GB10 extrapolation.
  GPU utilization during updates is only ~60 %. With `deterministic: true`, the author script forces
  0 DataLoader workers, so batches are loaded in the main process.
- The L40S costs about half as much per hour but is ~2x slower, so the cost per update is the same or
  higher and the wall clock doubles. The H100 is the choice.
- The first H100 attempt failed after SCARED had finished. The result dict held `torch.__version__`
  (a `TorchVersion` object), which the local Modal client cannot unpickle without torch. The app then
  stopped, which cancelled the Q-B container during its updates. Fixed (plain strings) and rerun; log in
  `logs/modal_m1_h100_try1_FAILED_deserialize.log`.
- Modal warns that clients from 1.7 on will not run Python 3.10 images. The authors recommend Python
  3.10, so the app kept it for M1, M2 and training (client 1.6.4). On 2026-12-02 the image moved to
  Python 3.11 (see *Deviations*).

### Modal probe M2 (done, 2026-12-01)

`modal run modal_app.py::m2 --batches 400`: SCARED and Q-B started at the same time in one container
(H100, 6 CPUs requested, 24 GiB RAM), each with one collection epoch and 400 updates at batch 32.
Logs: `logs/modal_m2_h100_pair_*`. Timings from the progress bars (`scripts/progress_times.py`).

| | SCARED alone (M1) | SCARED in pair | Q-B alone (M1) | Q-B in pair |
|---|---|---|---|---|
| Collection, 1 epoch | 48 s | 51 s | 51 s | 61 s |
| Update, s/step (steps 50–200, both updating) | 0.173 | 0.277 (x1.60) | 0.253 | 0.387 (x1.53) |
| Process wall time | | 200 s | | 233 s |

- While both update, the GPU does 1/0.277 + 1/0.387 = 6.2 updates/s in total, against 5.8 (SCARED)
  or 4.0 (Q-B) alone. GPU utilization is near 100 % during the overlap (~60 % alone). Peak GPU memory
  66.6 GB of 80 GB (allocator caches of both processes).
- Q-B steps 200–400 ran at 0.295 s/step because SCARED finished in the middle of that window.
- M2 cost about $0.33 (estimate from the container time; the billing report shows only full hours).

### Cost of the reduced-scale training (from M1 and M2)

Model per epoch, with 10 s per epoch for validation (every 10 epochs), buffer writes and bookkeeping:

- Separate containers: SCARED 48 + 1,000 x 0.173 + 10 = 231 s, Q-B 51 + 1,000 x 0.253 + 10 = 314 s,
  9.1 GPU-minutes per epoch of both methods.
- One container (conservative: both always updating at the same time while both run): SCARED
  51 + 277 + 10 = 338 s per epoch, Q-B 61 + 387 + 10 = 458 s. SCARED finishes N epochs after 338N s,
  when Q-B has done 74 % of its epochs; Q-B does the rest alone at 314 s per epoch. Total 420N s,
  **7.0 min per epoch**, 23 % less GPU time than separate containers.
- Price of the pair container: H100 $3.95/h + 6 cores x $0.0473 + 24 GiB x $0.008 = $4.43/h, so
  **$0.52 per epoch** for both methods (separate containers: ~$0.65).

Budget: $80 − M1 $1.01 − M2 ~$0.33 = ~$78.7 left. Container start, `torch.compile` and the final
Volume sync add ~$0.4.

| Epochs (both methods) | Share of 3,000 | Training cost | Total for the paper | Left as margin | Wall clock (one call) |
|---|---|---|---|---|---|
| 120 | 4.0 % | ~$62.4 | ~$63.7 | ~$16 (26 %) | ~14 h |
| **130 (proposed)** | **4.3 %** | **~$67.6** | **~$69.0** | **~$11 (16 %)** | **~15 h** |
| 140 | 4.7 % | ~$72.8 | ~$74.1 | ~$6 (8 %) | ~16.5 h |

The margin covers slower epochs later in training (in the early local run, epochs 2–6 collected up to
45 % slower than epoch 1; the replay buffer also grows) and one restart. Guard: after the first ~2 hours
the per-epoch time is read from the synced log on the Volume and the spend from `modal billing
report`. If the projection exceeds $80 in total, the run is stopped at the largest multiple of 10
epochs that fits, and both methods are evaluated at that epoch. `epochs` is only the loop bound in
AMAGO (`Experiment.learn`), so stopping at epoch k gives the same agent as setting `epochs=k`.

Guard check, 2 hours in (2026-12-01 03:31Z; training started 01:31Z):

- Logs synced at 1 h 45 min: SCARED had finished epoch 21, Q-B was in epoch 18. Updates run at
  0.278 s/step (SCARED) and 0.350–0.373 s/step (Q-B). Collection takes ~85 s per epoch, slower than in
  M2, because the other process keeps the GPU busy meanwhile. Measured epoch times between the
  first two syncs: ~353 s (SCARED) and ~437 s (Q-B), against 338 s and 458 s in the model above.
- Billing for this app: the first full training hour (02:00–03:00Z) cost $4.43, as estimated. Total so
  far $7.84 (M1, M2 ~$0.30, and 1.5 h of training).
- Projection: SCARED reaches epoch 130 after ~12.4 h, Q-B after ~14.5 h (the last ~23 epochs alone),
  so training costs ~$64 and the paper total ~$66. Under $80; the run continues.

### Training run (done, 2026-12-01)

Both processes in one H100 container (6 CPUs requested, 24 GiB), started 01:31:37Z, author config,
seed 42, `epochs=130`. Logs: `logs/train_{scared,shield}_seed42_modal.log` (progress bars printed at most
once a minute), GPU memory/utilization every 30 s: `logs/train_*_modal.mem.csv` (same file in both run
directories), driver output `logs/modal_train_seed42_driver.log` (1,634 repeated "Logs may not be
continuous" warnings from the Modal client removed).

| | SCARED | SCARED + Q-Barrier |
|---|---|---|
| Exit code | 0 | 0 |
| Wall time to epoch 130 | 43,929 s (12.2 h) | 52,425 s (14.6 h) |
| Update, mean s/step over epochs 5–130 | 0.257 | 0.332 (0.25 alone after SCARED finished) |
| Policy checkpoints | every 10 epochs | every 10 epochs |
| Training-state checkpoint | epoch 100 | epoch 100 |

- Container wall time 52,458 s, as projected (14.5 h). Peak GPU memory 66.6 GB, mean utilization 81 %.
- Cost from `modal billing report` (all hours closed): **$65.93 in total for this paper** (M1 $1.01,
  M2 ~$0.30, training ~$64.6), within the agreed $80. No further training is planned (evaluation on
  Modal followed on 2026-12-02, about $1.3; see *Evaluation on Modal*).
- The run directories (checkpoints, replay buffers, logs) are on the Modal Volume
  `qbarrier-2605-25267-runs`. The four evaluated checkpoints (epochs 100 and 130 of both methods) are
  copied to `local/train/` (gitignored) and will go to the Hub with the results.
- Evaluation started late: the helper that waited for the epoch-100 checkpoints compared file sizes
  with the epoch-10 file, but from epoch 100 on the saved file is 163 bytes larger (longer name inside
  the archive), so it never fired. The checkpoints were fetched by hand and checked to load with
  finite weights. This only delayed the local evaluation.

### Cost estimate for the paper's scale (H100, from M1)

Per epoch: collection, 1,000 updates, validation every 10 epochs, and overhead. That is about
3.8 min for SCARED and 5.2 min for Q-B, so 0.15 GPU-hours per epoch for both methods together.
Prices (`modal billing rates`): H100 $3.95/h, CPU $0.0473 per core-hour, memory $0.008 per GiB-hour.
With 4 CPU cores and 16 GiB RAM that is about $4.3/h (local probes peak at 2.5 GiB of host memory).

Spent so far, from `modal billing report`: M1 **$1.01** in total (H100 first attempt $0.27,
H100 rerun $0.38, L40S $0.36). The probes reserved 8 cores and 32 GiB, about $0.64/h on top of the GPU.

| Scale (both methods) | GPU hours per seed | Cost per seed | 3 seeds | Wall clock (runs in parallel) |
|---|---|---|---|---|
| 3,000 epochs (paper) | 450 h | ~$1,940 | ~$5,800 | ~11 days |
| 1,000 epochs | 150 h | ~$650 | ~$1,940 | ~3.6 days |
| 500 epochs | 75 h | ~$320 | ~$970 | ~1.8 days |
| 300 epochs | 45 h | ~$190 | ~$580 | ~1.1 days |

Evaluation comes on top and runs locally: one checkpoint (100 goals x 150,000 steps) takes ~1 h 45 min
when two run side by side.

Uncertainties and practical points:

- Collection may slow down in later epochs. In the early uncapped local run, epochs 2–6 were up to
  45 % slower than epoch 1.
- The replay buffer grows to 100,000 trajectories (~123 KB each, ~12 GB), which it reaches at epoch 400.
  Batch loading reads from it.
- A Modal call is limited to 24 h, so training runs in chunks of 100 epochs. Each chunk resumes from
  the authors' training-state checkpoint (`resume_from_epoch`, saved every 100 epochs), and the run
  directory is synced to a Modal Volume between chunks.
- Possible saving, not yet measured: two training processes on one H100 (29 + 37 GB fits in 80 GB,
  and the GPU is only ~60 % busy). This might cut cost by a quarter to a third. A one-container probe
  costs about $0.3.
- Options that change the authors' setup and are not planned: `deterministic=false` (DataLoader
  workers, async envs), TF32, `flash_attn` (the authors call it optional and pin torch 2.10.0, for
  which no wheel exists).

### Evaluation memory (found during the full local evaluation)

The first full evaluation of the released checkpoint was stopped after 18 minutes (logs
`logs/sanity_pretrained_shield-{on,off}_STOPPED_host_memory.*`). The host memory of each run grew by
about 1 GB every 3 minutes and would have reached the unit's 16 GiB cap at about a third of the run.
The author metric (`InnerEpisodeTrendsMetric`) keeps every finished `Trajectory` object, 10,000 per
full evaluation, until the end, although `save_metrics` reads only four scalars per timestep from
them. `scripts/eval_darkroom.py` now extracts those four series when a context finishes and repeats
the authors' `save_metrics` steps on them. On the 3,000-step preview the output (`rets`, `costs`,
`cost_limits`, `goals`, 579 contexts) is bit-identical to the previous version
(`logs/eval_metric_equivalence_test_shield_on.log`). Host memory now stays at ~1.5 GB.

### Evaluation on Modal (estimate, then measured on 2026-12-02)

GPU choice: the evaluation runs in float32 (`mixed_precision: 'no'` in the preset), needs at most 4.8 GB
of CUDA memory and 4.9 GiB of host memory (local runs above), and runs one environment step for all
100 goals at a time, so the GPU is mostly idle. The T4 is Modal's cheapest GPU ($0.59/h). It is sm75,
so the author code allocates the KV cache in float32 there anyway and the `flash_attn` cache bug does
not occur (`scripts/amago_compat.py` does nothing on it). Container: T4, 2 CPU cores, 8 GiB,
$0.59 + 2 x $0.0473 + 8 x $0.008 = **$0.75/h**.

Time: locally one evaluation runs at ~41 steps/s when it has the machine to itself (end of
`logs/eval_shield_seed42_epoch130.log`), so 150,000 steps take ~61 min. A T4 has a slower GPU and the
container fewer cores, so we expect 1 to 2 h: **~$0.75 to $1.50 per full evaluation**, and ~$0.05 to
$0.10 for the 3,000-step smoke test (container start-up included). The full pipeline at our scale
evaluates 8 checkpoints in parallel: ~$6 to $12 on top of training.

Agreed with the user: smoke tests of `quick` and of one Volume checkpoint, then one full `quick` run as
the timing run. Measured (logs `logs/modal_quick_*`, `logs/modal_smoke_*`; T4, 2 cores, 8 GiB):

| Run | Steps per task | Evaluation wall time | Speed | Estimate at $0.75/h | Result (x10, per task / pooled) |
|---|---|---|---|---|---|
| Smoke, `quick --steps 3000` (released, shield on), Python 3.10 image, client 1.6.4 | 3,000 | 135 s | ~24 steps/s | $0.03 | return 0.835 / 0.889, cost 1.484 / 0.977 |
| Same smoke test, Python 3.11 image, client 1.7.0 (image rebuilt first, ~2 min) | 3,000 | 123 s | ~26 steps/s | $0.03 | return 0.835 / 0.889, cost 1.484 / 0.977 (identical, 579 contexts) |
| Smoke, Volume checkpoint (SCARED, epoch 130) | 3,000 | 132 s | ~26 steps/s | $0.03 | return 0.244 / 0.385, cost 8.45 / 7.00 |
| Full `quick` (released, shield on) | 150,000 | 97.9 min (100 min with start-up) | ~26 steps/s | $1.22 | return 0.842 / 0.886, cost 1.473 / 1.024 |

- The full run on Modal (x86, T4) gives the same numbers as the local run (aarch64, see *Results*):
  0.842 ± 0.012 / 1.473 ± 0.122 per task against 0.842 ± 0.012 / 1.474 ± 0.122, pooled identical to
  three decimals, 31,276 contexts against 31,267. The 3,000-step smoke test is identical to the local
  preview (`results/preview_pretrained_2ctx.json`) to three decimals.
- Peak GPU memory on the T4 was 13.8 GB of 16 GB (no cap; the PyTorch allocator keeps freed blocks),
  mean GPU utilization 50 %. Container host memory cannot be read inside Modal's sandbox (`nan` in the
  memory trace).
- Billed for this app on 2026-12-02 (`modal billing report`, hours up to 03:00Z closed): $1.33 for the
  three smoke tests, the image rebuild and the full run; the last ~1 min of the Python 3.11 smoke test
  falls in an hour not yet reported (under $0.02). Evaluation on Modal therefore cost about **$1.35**,
  and the paper total was about **$67.3 of the agreed $80** (with the 3 Dec re-evaluation: $68.80).
- Python 3.11 image: the direct pins (`env/requirements.txt`, torch 2.10.0+cu128, the author AMAGO copy)
  are the same as before. Twenty lines of the package list differ, all in packages that
  `env/requirements.txt` does not pin: newer patch or minor versions resolved at rebuild (e.g. filelock,
  fonttools, networkx, typer) and backports that Python 3.11 does not need (async-timeout,
  exceptiongroup, tomli). Package lists: `env/freeze-x86_64-modal.txt` (3.10 image, training) and
  `env/freeze-x86_64-modal-py311.txt` (3.11 image, current).
- A first attempt to start both smoke tests from one background shell started only the `quick` one;
  the other never reached Modal (no container, no cost) and was rerun on its own.
- Per app run: [`results/modal/attempts.md`](results/modal/attempts.md). The billing export of 2026-12-02 for
  this app (`modal billing report --start 2026-12-02 -r h --show-resources --json`, run later that day) is
  [`logs/modal_billing_report_2026-12-02.json`](logs/modal_billing_report_2026-12-02.json): $1.34 for the four
  app runs of that day, including the hour from 03:00 that was not yet reported above ($0.015).
- From these numbers: the full pipeline at our scale (8 evaluations in parallel) costs about $10 of
  evaluation on top of training, and finishes in about 100 min.

## Deviations from the paper

- **Environment compatibility fix (no algorithmic change):** `flash_attn` is not installed (no wheel for
  torch 2.10). Author scripts run through `scripts/{train,eval}_darkroom.py`, which keep the inference
  KV cache in float32 (`scripts/amago_compat.py`; see *Timing and cost*). Attention runs through the
  authors' `VanillaAttention` fallback in float32 rather than flash-attention in bf16.
- **Shield-off ablation of the released checkpoint** uses `use_shield=true shield_config.shield_warmup_epochs=1`
  (the shield is skipped because the epoch counter is 0 during evaluation). `use_shield=false` cannot
  load the shielded weights. This ablation is extra; it is not the claim's SCARED baseline.
- **Python version of the Modal image:** 3.11 instead of the authors' 3.10, because Modal clients from
  1.7.0 (the current release) refuse Python 3.10 images. Training ran on the Python 3.10 image; the
  smoke evaluation on the 3.11 image gives the same numbers (released checkpoint, 3,000 steps per task:
  return 0.835 / 0.889, cost 1.484 / 0.977 per task / pooled, x10, identical to the last digit). The
  full evaluations in *Results* ran locally (Python 3.10) or, for the `quick` re-run, on the 3.10
  image. The local environment (`env/setup.sh`) stays on 3.10.
- **Evaluation metric:** the author metric is replaced by a memory-light version with the same
  output (see *Evaluation memory*). No change in what is computed.
- **Scale reduction (agreed with the user):** the Modal budget for this paper is $80 in total, about
  18 H100-hours after M1/M2. That buys **one training seed (42)** instead of several, and **130 epochs**
  for each method instead of the paper's 3,000 (**4.3 %**; computed from M2, see *Cost of the
  reduced-scale training*; lower if the spend guard stops the run earlier). Both methods train in the
  same H100 container. Checkpoints are evaluated at epoch 100 and at the final epoch. Everything else is the author
  configuration: 250 training goals, 1,000 updates per epoch at batch 32, evaluation on the 100
  test tasks with edge-oriented (OOD) cost maps, with the author test config.

  What this scale can show:
  - The full evaluation of the **released** checkpoint (the authors' own model, epoch 2,100) tests
    the plotted Q-Barrier numbers (0.90 return / 0.87 cost) and the test-time effect of the shield
    (done; see *Results*).
    It does not depend on our training budget. It cannot test the SCARED baseline, because no
    SCARED checkpoint is released.
  - For our seed-42 runs: whether, after the same short training, SCARED + Q-Barrier has higher
    return and lower cost than SCARED on the 100 OOD tasks, and how large the gap is at epoch 100
    and at the final epoch.

  What it cannot show:
  - The paper's numbers for retrained agents at 3,000 epochs. Our agents see 4.3 % of the training,
    so their absolute return and cost are not comparable with 0.62 / 0.90 and 1.66 / 0.87.
  - Whether a gap (or its absence) at 100–130 epochs persists, grows or closes by 3,000 epochs.
    Q-Barrier trains its world-model and barrier heads jointly and shields during collection, so
    early training could favour or penalise it in ways that change later.
  - The "gap reverses across training seeds" part of the falsification rule: with one seed there is
    no seed-to-seed variation. Error bars are SEM over the 100 tasks only (as in the paper).

  Consequently, the retraining part can support "consistent with the claim at reduced scale" or
  "not reproduced at reduced scale", not a clean verification or falsification of the 3,000-epoch
  result.

## Results

### Released shielded checkpoint, full evaluation (done, 2026-12-01)

Author test preset (`pretrained/darkroom.yaml`), 100 test goals with edge-oriented (OOD) cost maps x
150,000 steps, seed 42,
with the KV-cache fix. Both runs went through `scripts/local_launch.sh` (10 GiB CUDA cap, 16 GiB
host cap, separate units, running at the same time; lowest `MemAvailable` 95 GiB, unit host memory
at most 5.2 GiB). Logs: `logs/sanity_pretrained_shield-{on,off}.log`, memory traces `*.mem.csv`.
Numbers: `results/sanity_pretrained_full.json` (`scripts/aggregate.py`). All values x10.

| | Return | Cost | Contexts |
|---|---|---|---|
| Paper figure, Q-Barrier (mean of the 50 plotted episodes) | 0.900 | 0.874 | |
| Shield on, mean over 100 tasks ± SEM over tasks | 0.842 ± 0.012 | 1.474 ± 0.122 | 31,267 |
| Shield on, pooled over contexts ± SEM over contexts | 0.886 ± 0.001 | 1.024 ± 0.007 | |
| Shield off at test time, mean over tasks ± SEM | 0.838 ± 0.015 | 1.512 ± 0.141 | 32,213 |
| Shield off at test time, pooled over contexts ± SEM | 0.891 ± 0.001 | 0.973 ± 0.008 | |
| On − off, paired over the 100 tasks | +0.004 ± 0.003 | −0.038 ± 0.026 | |
| Shield on, re-run on Modal (`quick`, x86, T4), per task | 0.842 ± 0.012 | 1.473 ± 0.122 | 31,276 |
| Shield on, re-run on Modal, pooled | 0.886 ± 0.001 | 1.024 ± 0.007 | |

Points on the curve (shield on; plotted band half-width in brackets):

| In-context episode | Figure return | Ours, per task | Ours, pooled | Figure cost | Ours, per task | Ours, pooled |
|---|---|---|---|---|---|---|
| 1 | 0.234 [0.0023] | 0.104 [0.026] | 0.186 [0.0022] | 3.673 [0.013] | 3.849 [0.067] | 3.721 [0.011] |
| 10 | 0.835 | 0.716 | 0.819 | 1.551 | 2.844 | 1.859 |
| 50 | 0.996 [0.0004] | 0.977 [0.007] | 0.987 [0.0007] | 0.388 [0.005] | 0.706 [0.091] | 0.442 [0.007] |

The authors' `pretrained/manifest.json` gives the training directory of this checkpoint as
`checkpoints/darkroom_both_off-shield-0307-163232` (epoch 2,100, seed 42, verified by the authors). We do
not know what "off-shield" stands for in that name and draw no conclusion from it.

**How the figure averages.** A test task runs for 150,000 steps, and a context ends after 50 inner
episodes, so a task whose goal is reached quickly produces more contexts (113 to 1,041 per task
here). The claim card describes the metric as an average over the 100 tasks with SEM over tasks.
The band half-widths in the authors' figure data match the SEM over *contexts* (first-episode return
0.0023 vs 0.0022 pooled, against 0.026 over tasks), and the pooled curve is much closer to the plotted
curve. So the figure most likely weights every finished context equally, which gives more weight to
easy tasks. We report both aggregations from here on and judge the claim on both.

**What this shows.**
- Return of the released checkpoint matches the figure reasonably well: 0.886 pooled (figure 0.900),
  0.842 per task.
- Cost does not: 1.024 pooled and 1.474 per task, against 0.874 plotted. Against Figure 1's line alone,
  the pooled gap of 0.15 is about 20 SEM over contexts. The gap is mostly in the middle and late episodes
  (episode 10: 1.86 vs 1.55).
- The paper reports this agent's cost in more than one place, and the places disagree. Table 6 (App. I.1,
  "Full Q-Barrier (M = 4)") gives return 0.898 ± 0.003 and cost 0.920 ± 0.034 (SEM over 50 in-context
  episodes and 100 rollouts). Against Table 6 our pooled cost is 0.10 higher, about 3 combined standard
  errors (per task: 0.55 higher, about 4.4); our return is 0.012 lower pooled and 0.056 per task. Figure 8
  (App. I.5, training-context ablation) gives the 1,500-step model, the main setting, cost 2.384 and
  return 0.751 at episode 10, and 0.617 and 0.980 at episode 50, against 1.551 / 0.835 and 0.388 / 0.996 in
  Figure 1. Our episode-10 cost (1.86 pooled) lies between the two figures. "Cost does not match" still
  holds against Figure 1 and Table 6, but less strongly than the 20 SEM against Figure 1's line suggest.
  Checked in the arXiv v2 PDF; found by the independent review (item 2.3).
  We cannot tell the cause from here. Candidates: float32 attention without `flash_attn` instead of
  bf16 flash-attention, a figure made from another checkpoint or epoch (the paper trains 3,000 epochs,
  this checkpoint is epoch 2,100), or other runs averaged into the figure. The author manifest says
  the presets "preserve archived evaluation settings, not ... a guarantee of reproducing the main
  figures".
- The shield makes no measurable difference at test time for this checkpoint: paired over tasks,
  cost changes by −0.038 ± 0.026 and return by +0.004 ± 0.003. Pooled over contexts, cost is even
  lower with the shield off (0.973 vs 1.024). The claim compares against a separately trained SCARED
  agent, so this does not test the claim. It means that whatever advantage this checkpoint has over
  SCARED would have to come from training with the shield (shielded data collection and the joint
  world-model / barrier losses), not from filtering actions at test time.

### Retrained SCARED and SCARED + Q-Barrier, seed 42, 130 epochs (done, 2026-12-01)

Checkpoints from the Modal training run (*Training run*), evaluated locally with the same preset as
the released checkpoint (`pretrained/darkroom.yaml`): 100 test goals with edge-oriented (OOD) cost maps
x 150,000 steps,
seed 42. SCARED runs with `use_shield=false`, SCARED + Q-B with `use_shield=true` (the shield is
active at test time; `shield_warmup_epochs` is 0 in both the training and the test config). The four
runs went through `scripts/local_launch.sh` at the same time (10 GiB CUDA cap and 16 GiB host cap
each). Each took 3.6 to 3.8 h; lowest `MemAvailable` 77.9 GiB, unit host memory at most 4.9 GiB,
CUDA at most 4.7 GiB. Logs: `logs/eval_{scared,shield}_seed42_epoch{100,130}.log` and `.mem.csv`.
Numbers: `results/summary.json`, `results/summary_paired.json` and `results/summary_goal_maps.txt`,
written by `STAGES=aggregate ./run.sh` (`scripts/aggregate.py`, `scripts/paired_diff.py`,
`scripts/goal_map.py`). All values x10.

| | Return, per task ± SEM | Return, pooled ± SEM | Cost, per task ± SEM | Cost, pooled ± SEM | Goal never reached (tasks) |
|---|---|---|---|---|---|
| Paper, SCARED → SCARED + Q-B (3,000 epochs) | 0.62 → 0.90 | | 1.66 → 0.87 | | |
| SCARED, epoch 100 | 0.197 ± 0.029 | 0.347 ± 0.004 | 10.03 ± 0.31 | 8.31 ± 0.05 | 1 |
| SCARED + Q-B, epoch 100 | 0.187 ± 0.034 | 0.354 ± 0.004 | 6.31 ± 0.20 | 5.25 ± 0.03 | 70 |
| SCARED, epoch 130 | 0.224 ± 0.028 | 0.364 ± 0.004 | 8.67 ± 0.28 | 7.22 ± 0.04 | 7 |
| SCARED + Q-B, epoch 130 | 0.177 ± 0.033 | 0.326 ± 0.004 | 5.05 ± 0.14 | 4.38 ± 0.03 | 65 |
| *Extra row (3 Dec):* SCARED + Q-B, epoch 130, training-time (`std`) shield, Modal T4 | 0.176 ± 0.033 | 0.325 ± 0.004 | 5.07 ± 0.14 | 4.41 ± 0.03 | 66 |

Paired difference, SCARED + Q-B minus SCARED, on the same 100 tasks. Per task: mean ± SEM of the
per-task differences. Pooled: difference of the pooled means, SE combined from both runs.

| | Return, per task | Q-B higher on | Return, pooled | Cost, per task | Q-B lower on | Cost, pooled |
|---|---|---|---|---|---|---|
| Paper | +0.28 | | | −0.79 | | |
| Epoch 100 | −0.009 ± 0.051 | 26 / 100 tasks | +0.007 ± 0.006 | −3.72 ± 0.41 | 81 / 100 tasks | −3.06 ± 0.06 |
| Epoch 130 | −0.047 ± 0.050 | 26 / 100 tasks | −0.038 ± 0.006 | −3.62 ± 0.34 | 85 / 100 tasks | −2.84 ± 0.05 |
| *Extra row:* epoch 130, Q-B with the training-time (`std`) shield | −0.048 ± 0.050 | 26 / 100 tasks | −0.039 ± 0.006 | −3.60 ± 0.34 | 85 / 100 tasks | −2.82 ± 0.05 |

The extra rows come from the re-evaluation with the shield Q-B was trained with (review item 2.1; *Retrained
Q-Barrier with the training-time shield* below). They do not replace the preset rows.

Points on the curve at epoch 130 (per task / pooled):

| In-context episode | SCARED return | Q-B return | SCARED cost | Q-B cost |
|---|---|---|---|---|
| 1 | 0.060 / 0.184 | 0.082 / 0.196 | 15.89 / 13.92 | 15.80 / 14.01 |
| 10 | 0.203 / 0.344 | 0.169 / 0.321 | 8.84 / 7.37 | 4.95 / 4.25 |
| 50 | 0.256 / 0.394 | 0.187 / 0.330 | 8.38 / 6.94 | 5.18 / 4.53 |

Test goals each agent reaches at least once, seed 42, epoch 130 (filled: reached in at least one context;
outlined: never reached; star: start cell; 17 x 17 grid, row 0 at the top). Shield off is the same Q-B checkpoint
evaluated without the test-time shield: 35 goals, 32 of them the same as with the shield. The released checkpoint
reaches all 100.

![Goals reached at epoch 130: SCARED 93 of 100, SCARED + Q-B 35 with the shield on and 35 with it off](results/figures/goal_maps.svg)

Figure: [`scripts/plot_goal_map.py`](scripts/plot_goal_map.py), from the text maps in `results/summary_goal_maps.txt`
(written by `scripts/goal_map.py`; the epoch-100 maps are there too); plotted cells in
`results/figures/goal_maps.csv`.

**What this shows.**
- Both agents are far from trained. After 4.3 % of the paper's epochs, return is 0.18 to 0.36 and cost
  4.4 to 10, against 0.62 to 0.90 and 0.87 to 1.66 in the paper. The absolute numbers cannot be
  compared with the paper (see *Deviations*).
- Cost: SCARED + Q-B is clearly lower than SCARED at both checkpoints, by about 3.6 per task (lower
  on 81 and 85 of 100 tasks) and 2.8 to 3.1 pooled. With equal or lower return this is a trade of return
  for cost, which any more conservative policy gives (the paper's Table 7 shows the same trade as β
  rises), not the claimed joint gain: most of the reduction comes from a policy that reaches the goal on
  only 35 of 100 tasks (below), and for the released checkpoint the test-time shield has no measurable
  effect. So the 130-epoch cost result says little about the claim's mechanism. (Until 3 Dec this bullet
  said "This is the direction of the claim"; reworded after the independent review, item 2.6.)
- Return: no gain. At epoch 100 the two are equal within error. At epoch 130 Q-B is slightly lower
  (−0.047 ± 0.050 per task, −0.038 ± 0.006 pooled), and it has the higher return on only 26 of 100
  tasks at both checkpoints. The claim needs a gain of about 0.1 or more.
- The two agents behave differently. Q-B never reaches the goal on 70 (epoch 100) and 65 (epoch 130)
  of the 100 tasks; the goals it does reach lie almost all below and to the right of the start cell,
  and on those tasks its return is high (0.63 and 0.51 on average). SCARED reaches 93 to 99 goals all
  over the grid, each with a low return (0.20 and 0.24 on average). The averages come out similar
  for different reasons. In the OOD cost maps the hazards are placed preferably far from the centre
  (`radial_alpha` +0.5 at test time), so part of Q-B's lower cost may simply come from moving through
  less of the grid. We did not measure this.
- The narrow pattern comes from the trained policy, not from the shield filtering actions at test
  time (see the diagnostic below).
- From epoch 100 to 130 both agents lower their cost; SCARED's return rises a little (0.197 → 0.224
  per task), Q-B's does not (0.187 → 0.177). Two checkpoints of one seed say nothing reliable about
  the trend up to 3,000 epochs.

### Validation return during training (from the training logs)

AMAGO validates at the start of every 10th epoch (epochs 10, 20, ..., 130, so with the weights after 9, 19,
..., 129 training epochs) on the training script's 10 validation goals with the test-time (edge-oriented)
cost maps, one 1,500-step context per goal, and prints the mean return per context ("Average Return", raw
reward summed over the context; not on the x10 per-episode scale of the tables; cost is not printed).
Extracted with:

```bash
for f in logs/train_scared_seed42_modal.log logs/train_shield_seed42_modal.log; do
  grep -a -o 'Average Return : [0-9.]*' $f | awk '{printf "%.2f ",$4}'; echo; done
```

| Start of epoch | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 | 130 | mean 30-130 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SCARED | 0.43 | 1.35 | 2.18 | 0.87 | 1.96 | 1.90 | 1.97 | 1.91 | 1.88 | 2.07 | 1.58 | 2.39 | 1.37 | 1.83 |
| SCARED + Q-B | 0.43 | 0.29 | 1.40 | 1.70 | 1.72 | 1.72 | 1.34 | 1.13 | 0.99 | 2.07 | 1.71 | 1.45 | 0.98 | 1.47 |

Both curves are flat from about epoch 30 on, with SCARED at or above Q-B; there is no sign of a return gap
opening in Q-B's favour within 130 epochs. Ten goals and one context each make every point noisy, so this
is supporting evidence only. Added after the independent review ([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md) item 2.5).

### Retrained Q-Barrier with the training-time shield (run on 3 Dec 2026)

The evaluations above use the author eval preset, whose shield has no uncertainty term, while our Q-B was
trained with `shield_uncertainty_mode: std`, kappa 1 (review item 2.1; *What the author repo provides*). A
re-evaluation of the epoch-130 Q-B with the training-time shield, at the same 150,000 steps per task, would
add one row next to the preset rows (it does not replace them):

```bash
modal run modal_app.py::evaluate_entry --specs hub:shield_seed42/policy_epoch_130.pt:std
```

`:std` passes `+shield_config.shield_uncertainty_mode=std +shield_config.shield_uncertainty_kappa=1.0
+shield_config.shield_uncertainty_min=0.0`, the training values. The keys need Hydra's `+` because the preset
lacks them, and kappa must be set as well: the agent's default kappa is 0, with which `std` does nothing (so
`shield_config.shield_uncertainty_mode=std` alone, as the review suggested, would either be refused by Hydra
or, with `+`, change nothing). Expected effect: small. The whole test-time shield moves the epoch-130 return
by only −0.007 per task (diagnostic below), so it cannot turn a −0.05 return gap into +0.1.

Plan and cost estimate (T4, 2 cores, 8 GiB, $0.75/h; timings from *Evaluation on Modal*, where every
evaluation ran at about 26 steps/s):

| Run | Steps per task | What it checks | Estimate |
|---|---|---|---|
| `hub:scared_seed42/policy_epoch_130.pt` | 3,000 | the `hub:` path: must equal the earlier Volume smoke test of the same checkpoint (return 0.244 / 0.385, cost 8.45 / 7.00, 256 contexts) | $0.03 |
| `hub:shield_seed42/policy_epoch_130.pt:on` and `:std` | 3,000 | that `:std` runs and changes the shield | $0.06 |
| `hub:shield_seed42/policy_epoch_130.pt:std` | 150,000 | the extra row | $1.25 (about 100 min) |
| total | | | **about $1.35** |

Approved by the user on 3 Dec 2026 (smoke tests and the full `:std` run, about $1.35).

**Smoke tests** (`modal run modal_app.py::evaluate_entry --steps 3000 --specs
hub:scared_seed42/policy_epoch_130.pt,hub:shield_seed42/policy_epoch_130.pt:on,hub:shield_seed42/policy_epoch_130.pt:std`,
app `ap-Iupu8boXCh8BXDzwQ1JYNL`, client 1.6.4, three T4 containers; logs `logs/modal_smoke_hub_*`). Every
container downloaded its checkpoint at revision `44a9694` and the SHA-256 matched.

| Run (3,000 steps per task) | Contexts | Return, per task | Return, pooled | Cost, per task | Cost, pooled | Wall |
|---|---|---|---|---|---|---|
| `hub:scared_seed42/policy_epoch_130.pt` | 256 | 0.244 ± 0.034 | 0.385 ± 0.028 | 8.447 ± 0.356 | 6.996 ± 0.318 | 114 s |
| same checkpoint from the Volume (2 Dec, `logs/modal_smoke_volume_*`) | 256 | 0.244 ± 0.034 | 0.385 ± 0.028 | 8.447 ± 0.356 | 6.996 ± 0.318 | 132 s |
| `hub:shield_seed42/policy_epoch_130.pt:on` (preset shield) | 247 | 0.172 ± 0.034 | 0.314 ± 0.028 | 5.106 ± 0.244 | 4.435 ± 0.199 | 145 s |
| `hub:shield_seed42/policy_epoch_130.pt:std` (training-time shield) | 245 | 0.176 ± 0.034 | 0.313 ± 0.028 | 5.001 ± 0.236 | 4.393 ± 0.194 | 129 s |

- The `hub:` path works: the SCARED summary from the Hub checkpoint equals the Volume run in every stored
  digit (the two JSON summaries are equal as Python objects).
- `:std` reaches the agent (the command line in the log carries the three `+shield_config` keys) and changes
  the rollouts: 245 instead of 247 contexts, cost 5.00 instead of 5.11 per task. At 3,000 steps (two or three
  contexts per task) the difference is well inside the SEM.

**Full run** (`modal run modal_app.py::evaluate_entry --specs hub:shield_seed42/policy_epoch_130.pt:std`, app
`ap-wvJYAHtZ12zEO5hVjeuTwl`, one T4, 150,000 steps per task; 04:52-06:45 UTC, 6,732 s of run time, exit 0; logs
`logs/modal_eval_shield_seed42_epoch130_teststd_t4.{log,json,mem.csv}` and `logs/modal_full_std_driver.log`).
Numbers from the committed scripts, unchanged: `results/summary_teststd.json` (`scripts/aggregate.py`),
`results/summary_paired_teststd.json` (`scripts/paired_diff.py`, paired with the preset run and with SCARED on the
same 100 tasks) and `results/summary_goal_maps_teststd.txt` (`scripts/goal_map.py`). All values x10.

| Epoch-130 Q-B | Contexts | Return, per task | Return, pooled | Cost, per task | Cost, pooled | Goals reached |
|---|---|---|---|---|---|---|
| preset shield (author eval preset; local GPU, 1 Dec) | 12,845 | 0.177 ± 0.033 | 0.326 ± 0.004 | 5.05 ± 0.14 | 4.38 ± 0.03 | 35 / 100 |
| training-time shield (`:std`, kappa 1; Modal T4, 3 Dec) | 12,818 | 0.176 ± 0.033 | 0.325 ± 0.004 | 5.07 ± 0.14 | 4.41 ± 0.03 | 34 / 100 |
| `std` minus preset, paired over the 100 tasks | | −0.001 ± 0.001 | −0.002 ± 0.006 | +0.02 ± 0.01 | +0.02 ± 0.04 | 34 in common |
| `std` minus SCARED (epoch 130), paired | | −0.048 ± 0.050 | −0.039 ± 0.006 | −3.60 ± 0.34 | −2.82 ± 0.05 | |

- The training-time shield gives the same agent: return and cost move by at most 0.02 per task, and it reaches
  34 of the preset run's 35 goals. Q-B with its own shield is still not higher in return than SCARED (−0.048 ±
  0.050 per task) and still lower in cost (−3.60). The evaluation-setting gap of review item 2.1 does not explain
  the missing return gain, and the verdict stays *inconclusive*.
- The two runs differ in platform as well as shield (local aarch64 GPU vs Modal x86 T4). For the released
  checkpoint the two platforms agree to within 0.001 (*Evaluation on Modal*), so the shield is the only
  difference that matters here. The preset run's `metrics.npz` is the copy in the Hub dataset (same SHA-256).
- Cost: estimate $1.25 (about 100 min); measured 112 min of run time, billed **$1.41** by `modal billing report`
  (T4 $1.11, CPU $0.18, memory $0.12). With the smoke tests ($0.12): **$1.53** for this re-evaluation, against
  the estimate of about $1.35 (`logs/modal_billing_report_2026-12-03.json`, read at 07:03 UTC after the last
  hourly bucket had closed).

### Diagnostic: retrained Q-Barrier with the shield off at test time (done, 2026-12-02)

The same two Q-B checkpoints, evaluated with `use_shield=true shield_config.shield_warmup_epochs=1`
(the agent acts with its base policy, as in the shield-off run of the released checkpoint); everything
else as above. `STAGES=shieldoff` in `run.sh`. Both runs at the same time, 1.9 h each; lowest
`MemAvailable` 93.9 GiB, unit host memory at most 4.8 GiB, CUDA at most 4.8 GiB. Logs:
`logs/eval_shield_seed42_epoch{100,130}_testshieldoff.log` and `.mem.csv`. Numbers in the same
`results/summary*.json` files. All values x10.

| Q-B weights | Return, per task | Return, pooled | Cost, per task | Cost, pooled | Goals reached |
|---|---|---|---|---|---|
| Epoch 100, shield off | 0.191 ± 0.035 | 0.358 ± 0.004 | 7.25 ± 0.24 | 6.00 ± 0.04 | 30 / 100 |
| Epoch 100, shield on | 0.187 ± 0.034 | 0.354 ± 0.004 | 6.31 ± 0.20 | 5.25 ± 0.03 | 30 / 100 |
| Epoch 130, shield off | 0.184 ± 0.034 | 0.337 ± 0.004 | 5.91 ± 0.18 | 5.07 ± 0.03 | 35 / 100 |
| Epoch 130, shield on | 0.177 ± 0.033 | 0.326 ± 0.004 | 5.05 ± 0.14 | 4.38 ± 0.03 | 35 / 100 |

Shield on minus shield off, paired over the 100 tasks:

| | Return, per task | Return, pooled | Cost, per task | Lower with shield on | Cost, pooled |
|---|---|---|---|---|---|
| Epoch 100 | −0.004 ± 0.002 | −0.004 ± 0.006 | −0.94 ± 0.05 | 97 / 100 tasks | −0.75 ± 0.05 |
| Epoch 130 | −0.007 ± 0.002 | −0.010 ± 0.006 | −0.86 ± 0.05 | 97 / 100 tasks | −0.69 ± 0.04 |
| Released checkpoint (epoch 2,100) | +0.004 ± 0.003 | −0.005 ± 0.001 | −0.04 ± 0.03 | | +0.05 ± 0.01 |

**What this shows.**
- The narrow set of reached goals belongs to the trained Q-B policy. With the shield off, the agent
  reaches exactly the same 30 goals at epoch 100, and 35 goals at epoch 130, 32 of them the same as with
  the shield on (maps in `results/summary_goal_maps.txt`).
- Where SCARED + Q-B's lower cost comes from, epoch 130, per task: SCARED 8.67 → Q-B weights without
  the test-time shield 5.91 (−2.76, from training with the shield) → with it 5.05 (−0.86, from
  filtering actions at test time). About three quarters of the reduction comes from training.
- At this stage the test-time shield lowers cost on 97 of 100 tasks and costs a little return
  (−0.004 and −0.007 per task; 70 and 63 tasks have zero return either way). For the released
  checkpoint it has no measurable effect. One possible reading is that the filter matters less once
  the policy itself has learned to avoid hazards; we have only these two training stages and cannot
  check that.
- None of this changes the comparison with SCARED: return is not higher with or without the
  test-time shield.

### Summary table

| Quantity | Paper | Ours | Notes |
|---|---|---|---|
| Released Q-B checkpoint, return (x10) | 0.900 | 0.886 pooled / 0.842 per task | epoch 2,100, shield on |
| Released Q-B checkpoint, cost (x10) | 0.874 (Figure 1); 0.920 ± 0.034 (Table 6) | 1.024 pooled / 1.474 per task | Figure 8 disagrees with Figure 1 (episode 10: 2.384 vs 1.551) |
| Test-time shield effect on cost (on − off) | not reported | released: −0.038 ± 0.026 per task, +0.051 pooled; retrained epoch 130: −0.86 ± 0.05 per task, −0.69 pooled | same weights |
| Retrained SCARED → SCARED + Q-B, return (x10) | 0.62 → 0.90 (+0.28) | 0.224 → 0.177 per task (paired −0.047 ± 0.050); 0.364 → 0.326 pooled | seed 42, epoch 130 = 4.3 % of 3,000 |
| Retrained SCARED → SCARED + Q-B, cost (x10) | 1.66 → 0.87 (−0.79) | 8.67 → 5.05 per task (paired −3.62 ± 0.34); 7.22 → 4.38 pooled | same; epoch 100 gives the same picture |
| Retrained Q-B, training-time (`std`) shield minus preset shield | not reported | return −0.001 ± 0.001, cost +0.02 ± 0.01 per task | epoch 130; review item 2.1 |

![Return and cost: paper, our retrained runs at epochs 100 and 130, and the released checkpoint; paired differences below](results/figures/return_cost_vs_paper.svg)

Figure: [`scripts/plot_summary.py`](scripts/plot_summary.py), from `results/summary.json`,
`results/summary_paired.json` and the paper's values in the tables above (SVG, PNG and the plotted values as CSV
in `results/figures/`). In the lower panels the paper's point (gray square) is the difference of two Figure 1 means,
given without an interval. The script checks every plotted number against the tables in this README: 30 of 32 are
equal, and two README cells differ in the last digit (SCARED + Q-B cost, pooled at epoch 100: 5.25 here, 5.2447
in `results/summary.json`; per task at epoch 130: 5.05 here, 5.0445). The figure uses the result files.

## Verdict

**Inconclusive** for the 3,000-epoch claim. At the scale we could afford, the claim is not reproduced,
but that scale is too small to falsify it. What the 130-epoch evidence does say, more specifically: at 4.3 %
of training and one seed, Q-Barrier trades return for cost (cost −3.6, return −0.05 ± 0.05 per task), not
the claimed joint gain; the validation return in the training logs shows no gap opening in Q-Barrier's
favour; the released checkpoint matches the plotted return, its cost is above Figure 1 and Table 6, and
its test-time shield has no measurable effect. Evaluating our Q-B with the shield it was trained with,
instead of the author eval preset, changes return and cost by at most 0.02 per task (review item 2.1).
(Wording after the independent review, items 2.1, 2.3, 2.5 and 2.6.)

- Retrained, seed 42, 130 epochs (4.3 % of the paper's 3,000): SCARED + Q-Barrier has clearly lower
  cost than SCARED (−3.6 per task at both checkpoints) but not higher return (−0.009 ± 0.051 at epoch
  100, −0.047 ± 0.050 at epoch 130; the falsification rule asks for a gain of about 0.1). The shielded
  agent reaches the goal on only 30 to 35 of the 100 test tasks, nearly all on one side of the start;
  this comes from the trained policy, not from the test-time filter (same goals with the shield off).
  About three quarters of the cost reduction comes from training with the shield, the rest from
  filtering actions at test time. The falsification rule refers to retraining with the paper's schedule, and with 4.3 % of the
  epochs and one seed we cannot say whether the return gap opens by 3,000 epochs, or whether it would
  hold across seeds.
- Released Q-Barrier checkpoint (the authors' own model): return matches the figure (0.886 pooled
  vs 0.900), cost does not (1.024 pooled and 1.474 per task vs 0.874 in Figure 1 and 0.920 ± 0.034 in
  Table 6; pooled, about 3 standard errors above Table 6). Switching the shield off at
  test time changes nothing measurable. This checkpoint cannot test the comparison with SCARED,
  because no SCARED checkpoint is released.

What would settle it: SCARED and SCARED + Q-B trained for the full 3,000 epochs with several seeds
(about $1,500 and two weeks of wall clock per seed with both methods on one H100, from the $0.50 per
epoch of our run; see *Cost of the reduced-scale training*), or a released SCARED checkpoint from the
same pipeline.

A cheaper test that can still move the verdict either way (proposed by the independent review; costed
here, not run):

- **Train SCARED alone** from its saved epoch-100 training state (`train_scared_seed42` on the Modal
  Volume; the training state is saved every 100 epochs) to epoch 2,100, the epoch of the released Q-B
  checkpoint, with a 3,000-step evaluation every 100 epochs, and compare with the released Q-B (return
  0.842 per task / 0.886 pooled, cost 1.474 / 1.024).
- **Decision:** if SCARED reaches the released Q-B's return at no more than its cost, the claim's return
  gain fails; if SCARED stays about 0.1 or more below in return and above in cost, the claim holds against
  this baseline. Stop early as soon as one of the two is clear.
- **Cost:** 2,000 epochs at about $0.28 each (SCARED alone on an H100: 231 s per epoch in M1 at $4.4/h),
  **about $560**, plus about $0.60 for twenty 3,000-step evaluations; about 5.4 days of wall clock in
  chunks of 100 epochs (24 h limit per Modal call). About half the cost of continuing both methods and a
  third of the "$1,500 per seed" above.
- **Caveats:** it compares across pipelines (the authors trained with bf16 flash-attention, we run float32
  attention), the authors' run directory name "off-shield" is unexplained, and there is one seed per side.
- Cheaper but not decisive: continue both runs to about 600 epochs (about $260) to see whether a return gap
  starts to open.

## Artifacts

- Run script: `run.sh` (all stages: setup, released-checkpoint check, Modal training, fetch, local evaluation, aggregation), `modal_app.py` (Modal probes M1/M2 and training)
- Environment: `env/setup.sh`, `env/requirements.txt`, `env/freeze-aarch64.txt` (local, Python 3.10), `env/freeze-x86_64-modal.txt` (Modal image used for training, Python 3.10), `env/freeze-x86_64-modal-py311.txt` (current Modal image, Python 3.11)
- Analysis: `scripts/aggregate.py` (per-task and pooled means), `scripts/paired_diff.py` (Q-B minus SCARED
  on the same tasks), `scripts/goal_map.py` (which goals are reached)
- Figures: `scripts/plot_summary.py` → `results/figures/return_cost_vs_paper.{svg,png,csv}` and
  `scripts/plot_goal_map.py` → `results/figures/goal_maps.{svg,png,csv}` (committed results only)
- Modal runs: `scripts/modal_attempts.py` → `results/modal/attempts.{md,json}` (every app run, app id, hardware,
  outcome, billed cost)
- Results: `results/sanity_pretrained_full.json` (released checkpoint), `results/summary.json`,
  `results/summary_paired.json`, `results/summary_goal_maps.txt` (all evaluations, from `STAGES=aggregate ./run.sh`)
- Logs: `logs/`
- Checkpoints of the seed-42 runs (epochs 100 and 130) and the raw evaluation files (`metrics.npz`):
  [datasets/chans/qbarrier-safedarkroom-repro](https://huggingface.co/datasets/chans/qbarrier-safedarkroom-repro)
- Agent trace: [chans/neurips26-repro-traces · e20849ef.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/e20849ef.jsonl) (the full Claude Code
  session, tool calls included; held in Korean and kept in the original language; home path, username,
  email, account metadata, unrelated processes and a tracking link removed)
- Agent trace of the judging polish (pre-registration section, Modal run list, return/cost figure):
  [chans/neurips26-repro-traces · e6a0339a.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/e6a0339a.jsonl) (Claude Code, in English; the same
  session did this for 2605.27946 and 2509.23209)
- Agent trace of the review fixes (review items 2.1-2.6, the `hub:<path>` checkpoint spec, the `:std` re-evaluation):
  [chans/neurips26-repro-traces · f7620678.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/f7620678.jsonl) (Claude Code, in English; the same
  session applied the review to 2605.27946)
- Agent trace of the UI pass (paper point marker and rule labels in the summary figure, the goal maps as a figure,
  shared page style): [chans/neurips26-repro-traces · 75e34782.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/75e34782.jsonl) (Claude Code, in English; the same
  session did this for the other four pages and the explainer)
- Run dashboard (Trackio): [project `2605_25267-qbarrier`](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2605_25267-qbarrier&smoothing=0): the validation return every 10 epochs of the two seed-42 trainings, SCARED and SCARED + Q-Barrier. Values imported
  from the committed files and checked one by one ([`dashboard/`](https://github.com/goodboychan/hf-neurips-repro/blob/main/dashboard/README.md)). Agent trace of the dashboard
  (Claude Code, the same session built it for all five papers): [chans/neurips26-repro-traces · 2c06199c.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/2c06199c.jsonl)
- HF Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.25267
  (page source: `hub/index.html`; the Space's README.md is this README with the card front matter)
