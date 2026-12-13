# Context Value Informed In-Context Reinforcement Learning

- arXiv: https://arxiv.org/abs/2509.23209v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2509.23209
- Authors: Wenhao Zhang, Shao Zhang, Xihuai Wang, Yang Li, Ying Wen
- Status: **verified for two training seeds of our own (0 and 1)** (pre-registered rule: all four zero/frozen
  cells hold, for each seed). These are not the authors' checkpoints: none is released, so both seeds were trained
  by us with the release trainer. Seed 0 gave the pre-registered verdict (2 Dec). Seed 1 was added on 7 Dec under
  the same rule, with its reporting fixed before its training: its gate passes and its four cells hold.
- Agent: Claude Code
- Submission Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209
- Checkpoints and trace files: https://huggingface.co/datasets/chans/cvicrl-minigrid-table11-repro
- Compute: local GPU workstation (NVIDIA GB10, aarch64). The x86 check of the evaluation (4 Dec) ran on Modal
  (T4; *Re-running*).

## Claim (from the hackathon claim list)

> Zeroing or freezing the deployed value-token feedback sharply reduces returns of the same pretrained CV-ICRL policy, supporting reliance on token content and continued write-back.

Source in the paper: Table 11

## Reproduction details (from the claim list)

- **Metric**: Per-stream mean complete-episode return then equal 20 stream aggregation/population SD. Also preserve raw critic output versus actual fed token traces; intervention relies on running maxima, not writing each instantaneous raw prediction.
- **The paper reports**: Table 11 normal/zero/frozen AER: SimpleCrossingS9N3 .942 ± .020/.090 ± .152/.286 ± .296; BlockedUnlockPickup .936 ± .027/.097 ± .124/.241 ± .219. Dispersion is population SD over 20 streams. These values differ from the main-table reference because this is a separate 8,000 step intervention setup.
- **Counts as reproduced if**: Requires authentic checkpoint and historical evaluator/intervention parity, then independently verified token-state behavior and complete returns under all three arms. Calibrate stochastic scoring and valid-alternative controls before publication; no executed reproduction exists.
- **Author code**: https://github.com/Bluixe/CV-ICRL (pinned at commit 8b3b44e85ef652678691dba3c4c0a5912b8f1207); https://huggingface.co/datasets/bluixe/CV-ICRL (pinned at commit fefa021a1692670c991f3d63b80412ef2057babc)
- **Compute the authors report**: Table 13 original experiments one RTX 3090 24 GB. MiniGrid Stage 1 PPO 24 h per task type, Stage 2 ICRL 8 h per method/task type; six task types and four methods contribute 144 + 192 GPU-hours. Study total 512 GPU-hours excludes added baselines, supervision, deployment interventions and tuning. Some additions use RTX 4090.

## What the paper and the release say about the Table 11 setup

- **Interventions** (paper, Appendix D.9; release `eval_cv_minigrid.py` + `e1_minigrid_diagnostics.ScalarWritebackState`):
  the raw critic prediction v̂_t goes through a running maximum, m_-1 = 0, m_t = max(m_t-1, v̂_t). *normal*
  writes m_t into the context, *zero* writes 0, *frozen* writes m_0 = max(0, v̂_0) at every step. Context
  (FIFO, 400 transitions) and the write-back state are kept across episode resets for all 8,000 steps.
  The running maximum is never reset, so under *normal* the written token is non-decreasing over the
  whole stream. The evaluator stages the token with a leading zero and the model shifts it again, so the
  newest written token is not read by the current action (release notes; kept as is).
- **Evaluator** (release `scripts/run_minigrid_feedback.sh`): 20 streams with environment seeds 0–19,
  8,000 steps, `--torch-seed 0` (action sampling), categorical sampling, AER = mean of completed-episode
  returns per stream, then mean ± population SD over the 20 streams. The release notes say the CV-ICRL
  table references use seeds 0–19.
- **Training** (release `train_cv_minigrid.py` defaults): H 400, 4 layers / 4 heads / 256 dims, 15 epochs,
  batch 32, AdamW lr 1e-3, weight decay 1e-4, seed 0, loss = sum-reduced action CE + value MSE. The paper
  gives the backbone (D.3) and, for the added baselines, "15 epochs, effective batch size 32, training seed 0"
  (D.7). The release README says this trainer is a new-run implementation, not the archived sampler order
  or checkpoint bytes.
- **Layouts** (found while building the explainer; `scripts/check_layouts.py`, `logs/explainer/check_layouts.log`):
  the vendored MiniGrid reuses the seed of the first `reset` at every later reset (`fix_seed` in `minigrid_env.py`),
  so each stream replays one layout in all its episodes, and the agent learns that layout in context. The 20 seeds
  give 19 distinct SimpleCrossingS9N3 layouts (seeds 0 and 2 coincide) and 20 BlockedUnlockPickup layouts.
- **Which checkpoint epoch Table 11 used is not stated** in the paper or the release. The release README's
  evaluation example uses the final `epoch_15.pt`; we fix epoch 15 in advance (Decision rule below).
- **Value tokens in the training data** are the evaluated return of the source PPO checkpoint
  (`rewards` = J, manifest semantics `evaluated_source_checkpoint_return`). Range over the full training
  files: SimpleCrossingS9N3 0.090–0.953 (27 distinct values), BlockedUnlockPickup 0.000–0.963 (32 distinct
  values). A zero token is therefore outside the SimpleCrossingS9N3 training range but inside the
  BlockedUnlockPickup one.

## Environment

- `env/setup.sh` builds a Python 3.9.15 venv with the author pins (`env/requirements.txt`) and the vendored
  Minigrid, stable-baselines3 and sb3-contrib installed editable from the author checkout.
- x86 (judges): torch **2.6.0** (CUDA 12.4 wheel), as the authors. Local aarch64: torch **2.7.1+cu128**
  (no aarch64 CUDA wheel of 2.6.0 exists, and the GB10, compute capability 12.1, needs CUDA ≥ 12.8;
  2.7.1 is the closest release with a Python 3.9 aarch64 CUDA wheel). Frozen local environment:
  `env/freeze-aarch64.txt`; x86 (Modal T4, 4 Dec, *x86 check*): `env/freeze-x86_64.txt`.
- Added to the author pins: `pandas==2.2.3` and `cloudpickle==3.1.1` (dependencies of the vendored SB3, which
  the author requirements leave out; SB3 fails to import without pandas) and `huggingface_hub==0.36.0` (for
  the authors' `download_data.py`).
- System libraries: opencv-python (author pin 4.7.0.72) needs libGL and glib. A desktop has them. A minimal
  Linux image needs `apt-get install libgl1 libglib2.0-0`. Without them, on x86 (Modal, debian-slim, 4 Dec),
  `pytest -q tests` fails at collection and `scripts/eval_frozen_at.py` fails at import, both with `ImportError:
  libGL.so.1`, while `eval_cv_minigrid.py` itself runs (`logs/x86/probe1_no_libgl/`). The Python environment
  is the same either way.
- Author checks in this environment: `pytest -q tests` **62 passed** (as in the release notes;
  `logs/setup/pytest.log`); `tests/smoke_release.py` **23 commands passed** (core smoke without Procgen;
  `logs/setup/smoke_release.log`).

## Data

Downloaded with the authors' `download_data.py` at dataset commit `fefa021a…` (only these two files);
SHA-256 match the authors' `manifest.json` (`logs/download/sha256.txt`, `logs/download/download.log`):

| File | Bytes | SHA-256 |
|---|---|---|
| `MiniGrid/MiniGrid-SimpleCrossingS9N3-v0/train_traj-relabel.pkl` | 11,152,000,471 | `d47c5aa70b975db43119ae011423723bebd05558d9d1266a7fff7025db95ef39` |
| `MiniGrid/MiniGrid-BlockedUnlockPickup-v0/train_traj-relabel.pkl` | 11,152,000,471 | `e73d6530bd07ebc29079769e3d374a955cd23622ed07c137398bb39a14371b29` |

Each file: observations uint8 [170000, 400, 3, 7, 7], actions int64, rewards (value tokens) float64,
dones bool. `scripts/make_val_split.py` opens them with an unpickler that only allows numpy array
reconstruction (both files pass, so the author loader's plain `pickle.load` rebuilds numpy arrays only).

**Validation stand-in.** The release has no validation histories, but the trainer requires `--val-data`.
`scripts/make_val_split.py` writes the **last 1,000 rows** (169000–169999) of each training file to
`val_last1000.pkl` (SHA-256 SimpleCrossingS9N3 `6a2974de…`, BlockedUnlockPickup `14fdcbfd…`; details
in `logs/download/val_split_*.log`). The training file is unchanged, so **every validation loss reported
here is in-sample**. The validation loss plays no part in checkpoint selection (epoch 15 is fixed).

## Memory: uint8 loader (bit-identical)

`MinigridDataset` converts each task's whole observation array to float32: 57.6 GiB peak RSS measured on
the SimpleCrossingS9N3 file. `scripts/train_uint8.py` runs the author trainer unchanged except that this one
class is replaced by a subclass that keeps observations as uint8 (12.0 GiB) and converts each sample to
float32 in `__getitem__` (exact). Parity check (`results/loader_parity.json`, logs in `logs/parity/`):
30 training batches + 30 validation batches of the real SimpleCrossingS9N3 file with both loaders on the
local GPU. **All 60 per-batch losses, `metrics.json` and all 66 tensors of the saved checkpoint are
bit-identical.**

## Timing (local, measured) and cost estimate

| Step | Measured | Projection |
|---|---|---|
| Training, one task alone on the GPU | 0.222 s/batch (median of 300 batches), data load 9 s, 12.0 GiB RSS, 4.3 GiB CUDA | 5,313 batches/epoch → 19.7 min/epoch → **4.9 h for 15 epochs** per task |
| Training, both tasks at once | 0.429 s/batch each (GPU-bound, no gain) | run the tasks one after the other |
| Evaluation | 400 steps × 20 streams in 14 s including start-up | ≤ 4 min per 8,000-step arm; 6 arms × 2 tasks ≈ 45 min |

Total for the planned runs: **about 10.5 h of local GPU time** (2 × 4.9 h training + 45 min
evaluation), no Modal spending. An optional second training seed adds another ~10 h.
Logs: `logs/timing/`.

**Actual seed-0 run** (`logs/driver_seed0.log`, `logs/driver_eval_sc_seed0.log`, per-job logs and memory
traces in `logs/train/`, `logs/eval/`):

| Job | Wall time | Peak memory |
|---|---|---|
| Train SimpleCrossingS9N3, 15 epochs | 4 h 09 min (16.6 min/epoch) | 12.1 GiB RSS, 4.2 GiB CUDA; free memory ≥ 83.5 GiB |
| Train BlockedUnlockPickup, 15 epochs | 4 h 48 min (shared the GPU with the SimpleCrossingS9N3 evaluation for the first 1.4 h) | same |
| Evaluation, 6 arms of SimpleCrossingS9N3 | 82 min (≈ 14 min/arm, alongside training) | 1.2 GiB RSS, 1.6 GiB CUDA |
| Evaluation, 6 arms of BlockedUnlockPickup | 40 min (≈ 6.7 min/arm, GPU alone) | same |

End to end 9 h 37 min, no Modal spending. Evaluation took longer than the 400-step timing projected.

**Actual seed-1 run** (7 Dec, 13:00:23 to 22:38:49 UTC; `logs/driver_seed1.log`, `logs/driver_eval_sc_seed1.log`,
per-job logs and memory traces `logs/train/seed1_*`, `logs/eval/seed1_*`). Same launch as seed 0: every job in its
own unit through `scripts/local_launch.sh` (training: GPU cap 16 GiB, host cap 24 GiB; evaluation: 8 and 16 GiB),
one training job at a time, and the SimpleCrossingS9N3 evaluation beside the BlockedUnlockPickup training.

| Job | Wall time | Peak memory |
|---|---|---|
| Train SimpleCrossingS9N3, 15 epochs | 4 h 09 min (13:00:23–17:09:22) | unit memory 22.6 GiB, 4.2 GiB CUDA; available memory ≥ 94.0 GiB |
| Train BlockedUnlockPickup, 15 epochs | 4 h 49 min (17:09:32–21:58:49; shared the GPU with the SimpleCrossingS9N3 evaluation for the first 1.4 h) | unit memory 21.9 GiB, 4.2 GiB CUDA; available memory ≥ 91.3 GiB |
| Evaluation, 6 arms of SimpleCrossingS9N3 | 84 min (≈ 14 min/arm, alongside training) | 1.3 GiB unit memory, 1.6 GiB CUDA |
| Evaluation, 6 arms of BlockedUnlockPickup | 40 min (≈ 6.7 min/arm, GPU alone) | 1.2 GiB unit memory, 1.6 GiB CUDA |

End to end 9 h 38 min, no Modal spending. All 14 jobs exited with code 0; none failed or was restarted, and the
watchdog never fired. The unit memory of the training jobs (cgroup `memory.current` in the `.mem.csv` traces) is
about 10 GiB above seed 0's 12.1 GiB. The likely reason is the page cache of the 10.4 GiB training file, which is
charged to the unit that reads it from disk; this was not checked further. It stayed under the 24 GiB cap.

## Decision rule (fixed before any intervention run)

Implemented in `scripts/aggregate.py` (committed together with this section).

1. **Checkpoint.** Training seed 0 with the author settings; evaluate **epoch 15** only. If epoch 15 fails
   the gate, no other epoch is picked for the verdict (other epochs may be reported as exploratory).
2. **Gate.** The normal arm (torch seed 0) must have AER ≥ 0.85 on both tasks, every one of the 20 streams
   must have at least one completed episode in every arm, and all arms must use the same checkpoint
   (SHA-256). Otherwise our checkpoint is not comparable to the paper's and the verdict is
   **inconclusive**, whatever the interventions do.
3. **Per cell** (task × {zero, frozen}): drop_i = AER_i(normal) − AER_i(intervention), paired by stream seed
   i = 0…19; mean drop with a two-sided 95% t interval (df 19). T = half the paper's drop:

   | Cell | Paper drop | T |
   |---|---|---|
   | SimpleCrossingS9N3 zero | 0.852 | 0.426 |
   | SimpleCrossingS9N3 frozen | 0.656 | 0.328 |
   | BlockedUnlockPickup zero | 0.839 | 0.4195 |
   | BlockedUnlockPickup frozen | 0.695 | 0.3475 |

   - **holds**: interval lower bound > 0 and mean drop ≥ T;
   - **fails**: interval upper bound < T (the drop is confidently less than half the paper's, or absent);
   - **unclear** otherwise.
4. **Verdict for our checkpoint**: **verified** if all four cells hold; **falsified** if any cell fails;
   **inconclusive** otherwise. Because the checkpoint is ours and not the authors', the verdict is about
   the claim's mechanism on a policy trained with the authors' code and data, not about their weights.
5. **Reported alongside, not part of the verdict**: the normal arm repeated with `--torch-seed` 1 and 2
   (evaluation noise); token-state checks from the traces (written token = running max of the raw
   prediction under normal, 0 under zero, max(0, v̂_0) under frozen; when the normal token stops changing;
   whether fed tokens lie inside the training token range); and an exploratory control, **frozen_final**
   (`scripts/eval_frozen_at.py`): each stream's token is held from step 0 at the value the normal arm
   had written at its last step. It separates "the token level matters" from "continued write-back
   matters".

After the SimpleCrossingS9N3 runs, three reporting-only fields were added to the token checks (how often
and from when the written token is above the training token maximum; commit "report how often the written
token exceeds the training token max"). The gate, the cell rule and the verdict logic are unchanged since
the commit that fixed this section.

### Second training seed (fixed on 7 Dec, before seed 1 was trained)

The verdict above rests on one training seed. A second one (training seed 1, both tasks) is trained with the
settings of seed 0: `SEEDS=1 EPOCHS=15 EVAL_EPOCH=15 NUM_STEPS=8000`, the uint8 loader, the same data, author
commit and evaluation arms (`LOCAL_GUARD=1 SEEDS=1 STAGES="train eval aggregate" ./run.sh`). How it is reported
is fixed here, before its training starts:

1. **Same rule.** Seed 1 is judged by the gate and the four cells above, with `scripts/aggregate.py` unchanged,
   at **epoch 15** only. If epoch 15 fails the gate, no other epoch is picked.
2. **The seed-0 verdict stays** as it was pre-registered and reported. The status line and the verdict then report
   both seeds as they come out:
   - the gate passes and all four cells hold: "verified for two training seeds of our own (0 and 1)";
   - the gate passes but a cell does not hold: the status names seed 1 and the cells that fail or are unclear;
   - the gate fails: the status says that seed 1 did not pass the gate.

   A failing seed is reported as plainly as a passing one.
3. **The comparison between the two seeds is descriptive**, with no test and no threshold: each cell's paired
   drop for both seeds side by side, and the normal arm's AER.

## Pre-registration

The decision rule was committed before any run it judges. Commit times are the git commit dates; "on GitHub" is
when the commit first reached GitHub (push times from the local reflog of `origin/main`). All times UTC.

| Step | Commit | Time (UTC) |
|---|---|---|
| Rule fixed: *Decision rule* above and [`scripts/aggregate.py`](scripts/aggregate.py) (gate, cell thresholds T, verdict) | [`6ec48a6`](https://github.com/goodboychan/hf-neurips-repro/commit/6ec48a6b0f6fddae49702ac5388e673ae9587fc6) | 2026-12-02 05:41:40; on GitHub 06:06:39 |
| Training of seed 0 started | | 2026-12-02 05:51:44 (`logs/driver_seed0.log`) |
| First run the rule judges: SimpleCrossingS9N3, normal arm, epoch 15 | | 2026-12-02 10:02:11 (`logs/driver_eval_sc_seed0.log`) |
| First commit with results the rule judges: SimpleCrossingS9N3, all arms | [`b301e37`](https://github.com/goodboychan/hf-neurips-repro/commit/b301e37b738108b5573a03c707af4e179283d739) | 2026-12-02 11:25:36; on GitHub 15:38:17 |
| BlockedUnlockPickup results and the verdict (seed 0) | [`3b58295`](https://github.com/goodboychan/hf-neurips-repro/commit/3b582958b6d220ec4f6c0a66e1f745af95d0b25f) | 2026-12-02 15:34:52; on GitHub 15:38:17 |
| Reporting of the second training seed fixed (*Second training seed* above) | [`100010b`](https://github.com/goodboychan/hf-neurips-repro/commit/100010bcb2b7354edfb5e1827def91216921cf13) | 2026-12-07 13:00:13; not on GitHub when the training started (pushed later, with the results) |
| Training of seed 1 started | | 2026-12-07 13:00:23 (`logs/driver_seed1.log`) |
| First seed-1 run the rule judges: SimpleCrossingS9N3, normal arm, epoch 15 | | 2026-12-07 17:09:40 (`logs/driver_eval_sc_seed1.log`) |
| First commit with seed-1 results: both tasks, all arms | [`b2bd69a`](https://github.com/goodboychan/hf-neurips-repro/commit/b2bd69adc27c50f1b893095acf2f473d895b2f20) | 2026-12-07 22:40:34 |

Before `6ec48a6`, the only evaluation was the timing run: 400 steps of the normal arm on a checkpoint trained for
300 batches (2026-12-02 05:37 UTC, AER 0.80; `logs/timing/eval_MiniGrid-SimpleCrossingS9N3-v0.log`). No zero or
frozen arm had run, and no epoch-15 checkpoint existed.

Later changes to the rule or the analysis code (`git diff 6ec48a6 HEAD -- papers/2509.23209-cv-icrl/scripts/aggregate.py`
shows all of them):

| Commit | Time (UTC) | File | Change | Reason |
|---|---|---|---|---|
| [`b301e37`](https://github.com/goodboychan/hf-neurips-repro/commit/b301e37b738108b5573a03c707af4e179283d739) | 2026-12-02 11:25:36 | `run.sh`, `scripts/plot_results.py` (new) | plot step after the aggregation | figures only |
| [`b242d0e`](https://github.com/goodboychan/hf-neurips-repro/commit/b242d0ecb6f7fdee6aacdb1eb8b0a7072a3807f7) | 2026-12-02 11:25:52 | `scripts/aggregate.py` | three token-state fields: share of steps above the training token maximum, streams that ever exceed it, median first step above it | reporting only; written after the SimpleCrossingS9N3 results existed |
| [`3b58295`](https://github.com/goodboychan/hf-neurips-repro/commit/3b582958b6d220ec4f6c0a66e1f745af95d0b25f) | 2026-12-02 15:34:52 | `scripts/aggregate.py`, `scripts/plot_results.py` | an arm with no completed episode gives null instead of an error, and no Wilcoxon test | found by the smoke test (`logs/smoke/`); `results/seed0/summary.json` is byte-identical |
| [`3b58295`](https://github.com/goodboychan/hf-neurips-repro/commit/3b582958b6d220ec4f6c0a66e1f745af95d0b25f) | 2026-12-02 15:34:52 | README, *Decision rule* | the paragraph that records `b242d0e` | |
| [`7d7ddcb`](https://github.com/goodboychan/hf-neurips-repro/commit/7d7ddcb5d2d891bb7932931d063687e59e8d2fb8) | 2026-12-03 07:52:30 | `scripts/plot_results.py`, `run.sh` (comment) | per-stream dots and value labels in `aer_by_arm`, a training-maximum line and a step-1 label in `token_traces` (with a check that the step-1 prediction is the same in every arm), SVG output | figures only (UI pass); `summary.json` and the verdict unchanged |

The gate, the thresholds T, the cell outcomes and the verdict logic are as committed in `6ec48a6`. Seed 1 was
judged with the same `scripts/aggregate.py` (no change to it since `3b58295`). The seed-1 rule commit `100010b` was
local when the training started; it reached GitHub together with the seed-1 results, so for seed 1 the order rests
on the git commit dates and the log timestamps, not on a push time.

## Plan

Task for the Claude Code session: [`task.md`](task.md).

- [x] Read the author code at the pinned commit and the paper's Table 11 setup (above).
- [x] Pinned environment; author unit tests and smoke run.
- [x] Download the released MiniGrid trajectories for SimpleCrossingS9N3 and BlockedUnlockPickup; SHA-256 checked.
- [x] Validation stand-in; uint8 loader with bit-identical parity check.
- [x] Timing run and cost estimate.
- [x] Decision rule fixed and committed.
- [x] Train the stage 2 CV-ICRL policy, seed 0, both tasks (no checkpoint is released; stage 1 PPO is skipped because its trajectories are released).
- [x] Run the 8,000-step intervention with normal / zero / frozen value-token arms over 20 streams; keep raw critic outputs and fed tokens; normal with 2 more torch seeds; frozen_final control.
- [x] Optional (user's call): a second training seed per task. Run on 7 Dec (approved by the user that day; task:
  [`tasks/cvicrl_seed1_task.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/tasks/cvicrl_seed1_task.md)): seed 1, both tasks, all arms; reporting fixed
  before the training (*Decision rule*, *Second training seed*); results under *Results*, *Second training seed*.
- [x] Write-up (results, token-state checks, verdict).
- [x] Space and Hub dataset (created and uploaded with the user's approval).
- [x] Award entry A, open checkpoints (task: `award_task.md`; the files named in this item and the next are in the
  GitHub folder): model repo with the two epoch-15 checkpoints and a
  model card generated from the result files (`hub/model_card.md`, `scripts/make_model_card.py`,
  `scripts/stage_model_repo.sh`). The card's commands were run word for word in a fresh folder
  (`scripts/test_model_card.py`, `results/model_card_test.json`, `logs/card_test/`).
- [x] Award entry B, explainer Space for a general audience: static page in `explainer/`, data built from the result files
  and traces by `scripts/build_explainer.py` and re-derived by `scripts/check_explainer.py`; illustrative clips by
  `scripts/render_episodes.py` (`logs/explainer/`).
- [x] x86 check of the published checkpoints in the judges' environment (task:
  [`tasks/cvicrl_x86_eval_task.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/tasks/cvicrl_x86_eval_task.md); *Re-running*, *x86 check*):
  - [x] `fetch` stage in `run.sh`, comparison plan and `scripts/compare_x86.py` committed before any x86 run
  - [x] smoke test of the chain on the CPU (`logs/smoke_fetch/cpu/`)
  - [x] smoke test on the local GPU with `LOCAL_GUARD=1`, after the FB runs had ended (`logs/smoke_fetch/gpu/`)
  - [x] Modal: authors' tests and timing on x86 (two probes; the first found the libGL gap), cost estimate
  - [x] user's approval of the full run
  - [x] full x86 evaluation and comparison: all four levels agree, the scored results are identical (*x86 check: result*)
  - [x] model card and Space page lines (`hub/model_card.md`, `hub/index.html`), uploaded with the x86 traces
    (dataset `65cc0c1`, model repo `7e56141`, Space `a357228`)

## Deviations from the paper

1. **Our own checkpoint.** No checkpoint is released, so the policy is trained by us with the release
   trainer on the released training histories. The claim card asks for the authors' checkpoint; we test the
   claim's mechanism on a policy trained with their code and data, not on their weights.
2. **Validation stand-in**: last 1,000 rows of each training file; validation losses are in-sample.
3. **Checkpoint epoch**: not stated for Table 11; we use epoch 15 (the release README's example).
4. **Local torch 2.7.1+cu128** instead of 2.6.0 (aarch64 / GB10); the x86 environment pins 2.6.0. Every arm of
   the evaluation was re-run with 2.6.0+cu124 on an x86 T4, and the episode returns are identical in all 240
   streams (*Re-running*, *x86 check: result*).
5. **uint8 loader** for training (bit-identical batches, checked above). `LOADER=author ./run.sh` uses the
   author loader.
6. **Evaluation arms one process each**: `run.sh` runs the three arms with the same command line as
   `scripts/run_minigrid_feedback.sh` (pinned commit) but one arm per process, so each local run goes
   through the CUDA cap; `--torch-seed` is passed explicitly (0 for the Table 11 arms, as the script's default).
7. **Scale**: the paper trains one seed (0) per task. We trained seed 0, which gives the pre-registered verdict,
   and, on 7 Dec, a second seed (1) with the same settings. Two seeds show that the result is not particular to
   seed 0; they do not estimate the variation between training seeds.
8. **Evaluator**: we use the release evaluator at the pinned commit. Its write-back state follows the
   archived evaluator named in the release (`E1_ARCHIVED_EVALUATOR_COMMIT = e5dbb9f…` in
   `e1_minigrid_diagnostics.py`), and that commit is not reachable from any branch of the public repository. The claim card's
   "historical evaluator parity" therefore cannot be checked.

## Results

Our checkpoint: training seed 0, **epoch 15**, release trainer with the author settings (SHA-256
SimpleCrossingS9N3 `130bb864…`, BlockedUnlockPickup `39926706…`; the same checkpoint in every arm).
Final training loss per token 1.2065 / 0.2775; in-sample validation loss 1.2038 / 0.2418
(`results/train/seed0/`). Evaluation: release evaluator, 20 streams (environment seeds 0–19), 8,000 steps,
`--torch-seed 0` unless noted. AER = mean ± population SD over the 20 streams. Full table:
`results/seed0/summary.md`; everything machine-readable: `results/seed0/summary.json`; per-stream episode
returns: `results/eval/seed0/<task>/<arm>.json`.

| Task | Arm | Paper AER | Ours AER | Success rate | Episodes / stream (min) | Paired drop vs normal [95% CI] | Rule |
|---|---|---|---|---|---|---|---|
| SimpleCrossingS9N3 | normal | 0.942 ± 0.020 | **0.942 ± 0.019** | 0.997 | 410.9 (193) | – | gate passes |
| SimpleCrossingS9N3 | zero | 0.090 ± 0.152 | **0.079 ± 0.138** | 0.157 | 26.6 (24) | 0.863 [0.800, 0.926] (T = 0.426) | **holds** |
| SimpleCrossingS9N3 | frozen | 0.286 ± 0.296 | **0.293 ± 0.289** | 0.461 | 44.0 (24) | 0.649 [0.515, 0.783] (T = 0.328) | **holds** |
| BlockedUnlockPickup | normal | 0.936 ± 0.027 | **0.945 ± 0.015** | 0.996 | 241.8 (125) | – | gate passes |
| BlockedUnlockPickup | zero | 0.097 ± 0.124 | **0.054 ± 0.094** | 0.095 | 14.1 (13) | 0.891 [0.844, 0.937] (T = 0.4195) | **holds** |
| BlockedUnlockPickup | frozen | 0.241 ± 0.219 | **0.264 ± 0.239** | 0.360 | 22.2 (13) | 0.681 [0.565, 0.798] (T = 0.3475) | **holds** |

In every one of the four cells, all 20 streams lose return (Wilcoxon p = 1.9e-6, the minimum for n = 20).
Every stream completed at least 13 episodes in every arm.

![AER per arm, paper vs ours, with our 20 streams as dots](results/seed0/aer_by_arm.svg)

Bars: mean AER over the 20 streams, with the value on top. Dots: each of our 20 streams. Whiskers: the paper's
population SD (Table 11 gives no per-stream values). frozen_final is our control, not in the paper
(`scripts/plot_results.py`, SVG and PNG in `results/seed0/`).

**Evaluation noise** (normal arm, same checkpoint, `--torch-seed` 0 / 1 / 2): SimpleCrossingS9N3 0.9415 /
0.9416 / 0.9415, BlockedUnlockPickup 0.9450 / 0.9441 / 0.9456. The spread (≤ 0.0015) is tiny next to the
drops (≥ 0.65). It covers action sampling only; for a second training seed see *Second training seed (seed 1)*
below.

**Exploratory control, frozen_final** (not in the paper, not part of the verdict). Each stream's token is held
from step 0 at the value the normal arm had written at its last step, with no write-back:

| Task | Token held (mean over streams) | AER | normal minus frozen_final [95% CI] |
|---|---|---|---|
| SimpleCrossingS9N3 | 0.985 | 0.950 ± 0.016 | −0.009 [−0.011, −0.007] (frozen_final higher in all 20 streams) |
| BlockedUnlockPickup | 1.042 | 0.943 ± 0.017 | 0.002 [−0.001, 0.006] (no difference) |

A constant high token gives the same return as normal write-back: on SimpleCrossingS9N3 slightly more, on
BlockedUnlockPickup the same. On our checkpoint, the zero and frozen drops come from the token's **level**
(0, or the first prediction m_0 ≈ 0.5). Write-back that keeps going is not needed once the token is high.
Two limits: the held level comes from the normal run's own end state, and it lies above every value token
in the training data.

### Token-state checks (from the trace `.npz` files)

![Raw critic prediction and written token per arm](results/seed0/token_traces.svg)

Gray band: the range of value tokens in the training data; dashed line: its maximum (0.953 / 0.963). The
labelled dip at step 1 is explained under *First prediction* below.

- **Write-back rule, exact in all 12 traces.** The written token equals max(0, running max of the raw
  prediction) under normal (three torch seeds), 0 under zero, and max(0, v̂_0) under frozen. Under
  frozen_final it equals the preset constant. Each was checked element-wise with `np.array_equal`.
- **First prediction.** v̂_0 is the same in every arm: SimpleCrossingS9N3 mean 0.511 (range 0.326–0.655),
  BlockedUnlockPickup 0.528 (0.440–0.608). At step 1 the raw prediction falls to ≈ 0.02 / 0.01, bit-identical
  in all four arms (`plot_results.py` checks this). The newest token the model reads at step 1 is the
  evaluator's staged leading zero, not yet a written token: `context_arrays` puts a 0 before the first written
  token, and the model shifts the tokens once more (release alignment, kept as is).
  From step 2 on it returns to ≈ 0.5 under normal and frozen. The running max is unaffected.
- **Normal.** The written token rises from 0.51 / 0.53 to a final 0.985 / 1.042 (mean over streams). It goes
  above the highest value token in the training data (0.953 / 0.963) in all 20 streams, after a median of
  1,527 / 123 steps. It then stays there: 80% / 98.5% of all steps feed a token above the training range.
  Changes after that are small increments (median last change at step 2,055 / 4,475).
- **Zero.** The written token 0 lies **below** the SimpleCrossingS9N3 training range (minimum 0.090) but
  **inside** the BlockedUnlockPickup one (minimum 0.000). Returns collapse on both tasks, so the zero drop is
  not only an out-of-distribution effect.
- **The critic follows the fed token more than the realized return.** Raw prediction, mean over the last
  1,000 steps, with the realized AER:

  | Arm | SimpleCrossingS9N3 | BlockedUnlockPickup |
  |---|---|---|
  | normal | 0.948 (AER 0.942) | 0.997 (AER 0.945) |
  | zero | 0.036 (AER 0.079) | 0.006 (AER 0.054) |
  | frozen | 0.546 (AER 0.293) | 0.559 (AER 0.264) |

  Under frozen, the critic predicts about twice the return the policy actually gets.

### Second training seed (seed 1)

Added on 7 Dec. Everything above this heading is seed 0 and is unchanged. Seed 1 was trained with the same command
and settings (`--seed 1`; 15 epochs, **epoch 15** evaluated; SHA-256 SimpleCrossingS9N3 `63a41ba9…`,
BlockedUnlockPickup `95f3c661…`; the same checkpoint in every arm). Final training loss per token 1.2067 / 0.2775;
in-sample validation loss 1.2035 / 0.2406 (`results/train/seed1/`). The evaluation is the same: 20 streams,
8,000 steps, `--torch-seed 0` unless noted. How this seed is reported was fixed before its training (*Decision
rule*, *Second training seed*). Full table: `results/seed1/summary.md`; machine-readable:
`results/seed1/summary.json`; per-stream episode returns: `results/eval/seed1/<task>/<arm>.json`.

| Task | Arm | Paper AER | Seed 1 AER | Success rate | Episodes / stream (min) | Paired drop vs normal [95% CI] | Rule |
|---|---|---|---|---|---|---|---|
| SimpleCrossingS9N3 | normal | 0.942 ± 0.020 | **0.945 ± 0.017** | 0.999 | 438.1 (199) | – | gate passes |
| SimpleCrossingS9N3 | zero | 0.090 ± 0.152 | **0.082 ± 0.144** | 0.169 | 26.8 (24) | 0.863 [0.797, 0.929] (T = 0.426) | **holds** |
| SimpleCrossingS9N3 | frozen | 0.286 ± 0.296 | **0.278 ± 0.321** | 0.423 | 50.8 (24) | 0.667 [0.517, 0.817] (T = 0.328) | **holds** |
| BlockedUnlockPickup | normal | 0.936 ± 0.027 | **0.929 ± 0.040** | 0.982 | 214.9 (62) | – | gate passes |
| BlockedUnlockPickup | zero | 0.097 ± 0.124 | **0.140 ± 0.230** | 0.176 | 17.2 (13) | 0.790 [0.681, 0.898] (T = 0.4195) | **holds** |
| BlockedUnlockPickup | frozen | 0.241 ± 0.219 | **0.234 ± 0.258** | 0.315 | 21.8 (13) | 0.695 [0.571, 0.820] (T = 0.3475) | **holds** |

The gate passes on both tasks, and `aggregate.py` gives "verified (for our checkpoint)" for seed 1. As for seed 0,
all 20 streams lose return in each of the four cells (Wilcoxon p = 1.9e-6), and every stream completed at least 13
episodes in every arm.

**The two seeds side by side** (descriptive; no test and no threshold):

| | Seed 0 | Seed 1 | Paper |
|---|---|---|---|
| SimpleCrossingS9N3, normal AER | 0.942 ± 0.019 | 0.945 ± 0.017 | 0.942 ± 0.020 |
| SimpleCrossingS9N3, zero drop [95% CI] | 0.863 [0.800, 0.926] | 0.863 [0.797, 0.929] | 0.852 |
| SimpleCrossingS9N3, frozen drop [95% CI] | 0.649 [0.515, 0.783] | 0.667 [0.517, 0.817] | 0.656 |
| BlockedUnlockPickup, normal AER | 0.945 ± 0.015 | 0.929 ± 0.040 | 0.936 ± 0.027 |
| BlockedUnlockPickup, zero drop [95% CI] | 0.891 [0.844, 0.937] | 0.790 [0.681, 0.898] | 0.839 |
| BlockedUnlockPickup, frozen drop [95% CI] | 0.681 [0.565, 0.798] | 0.695 [0.571, 0.820] | 0.695 |

The paper's drops are the differences of its Table 11 means. On SimpleCrossingS9N3 the two seeds are nearly the
same. On BlockedUnlockPickup, seed 1 differs in three ways:

- **A weaker normal arm.** AER 0.929 against 0.945. One stream (environment seed 1) reaches only 0.79, and the
  stream with the fewest episodes completes 62 (seed 0: 125).
- **A smaller zero drop**, 0.790 against 0.891. Under zero, 14 of the 20 streams stay at 0.02 or below and two reach 0.20 and
  0.28, but four (environment seeds 2, 9, 13, 18) keep an AER of 0.50–0.65. For seed 0 the highest zero-arm stream is at 0.39.
  The drop is still far above T = 0.4195.
- **More evaluation noise.** The normal arm with `--torch-seed` 0 / 1 / 2 gives 0.9291 / 0.9274 / 0.9334, a range
  of 0.006 (seed 0: 0.0015). On SimpleCrossingS9N3 it gives 0.9454 / 0.9452 / 0.9451.

**frozen_final, seed 1** (exploratory, not part of the verdict): the same picture as seed 0. SimpleCrossingS9N3:
token held at 0.992 (mean over streams), AER 0.949 ± 0.016, normal minus frozen_final −0.004 [−0.005, −0.003]
(frozen_final higher in all 20 streams). BlockedUnlockPickup: token held at 1.020, AER 0.934 ± 0.034, difference −0.005
[−0.015, 0.004] (no difference).

**Token-state checks, seed 1.** The write-back rule is exact in all 12 traces. v̂_0 is the same in every arm:
SimpleCrossingS9N3 mean 0.529 (range 0.362–0.669), BlockedUnlockPickup 0.524 (0.446–0.602). Under normal the
written token rises to a final 0.992 / 1.020 and goes above the highest training token in all 20 streams, after a
median of 696 / 193 steps; 92% / 97% of all steps feed a token above the training range. Raw prediction, mean over
the last 1,000 steps: normal 0.954 / 0.974, zero 0.005 / 0.394, frozen 0.577 / 0.538. The BlockedUnlockPickup zero
value of 0.394 (seed 0: 0.006) goes with the four streams that still solve the task under zero. Figures:
[`results/seed1/aer_by_arm.svg`](results/seed1/aer_by_arm.svg),
[`results/seed1/token_traces.svg`](results/seed1/token_traces.svg).

The explainer Space shows seed 0 only and was not rebuilt. Its card check (`scripts/check_explainer.py`, `check_card`)
counts every change under `results/` as a changed build input, so it now reports the seed-1 folders as changes since
the explainer's build commit, although the explainer reads only `results/seed0/` and `results/eval/seed0/`.

**Uploads for seed 1** (8 Dec, each approved by the user; uploaded with `parent_commit` and read back, every file
hash equal to the staged one):

- Hub dataset commit `41f393c`: `checkpoints/seed1/` (the two epoch-15 checkpoints; `checkpoints/SHA256SUMS` now
  lists four), `train/seed1/`, `eval/seed1/` (evaluator JSON and trace `.npz` of all 12 arms), and the card.
- Model repo commit `50d795f`: the card's training-seed line under *Limits* only. The repo still holds the seed-0
  checkpoints only; the user chose the dataset for seed 1.
- Space commit `b533f88`: a full sync of the paper folder (page, README, seed-1 logs and results). It also
  carried files that other sessions had committed but not yet uploaded (`logs/smoke_fetch/gpu/`, one line of
  `scripts/build_explainer.py`). This list reached the Space README in the commit after it.

## Verdict

**Verified for our checkpoint, by the pre-registered rule; not a test of the authors' checkpoint.** The
gate passes: normal AER is 0.942 / 0.945, every stream completes episodes in every arm, and all arms use
the same checkpoint. All four cells hold: zeroing or freezing the value token lowers AER by 0.65–0.89
(the paper: 0.66–0.85), the intervals are far from 0, and all 20 streams drop in every cell. Our
normal, zero and frozen AER are close to Table 11 on both tasks. (This paragraph is the seed-0 verdict of 2 Dec,
as pre-registered.)

**Second training seed (7 Dec): verified for two training seeds of our own (0 and 1).** Seed 1, trained and
evaluated with the same settings and judged by the same rule at epoch 15, also passes the gate (normal AER 0.945 /
0.929) and all four of its cells hold: drops of 0.67–0.86, every interval far from 0, all 20 streams dropping in
every cell. Its numbers differ from seed 0's most on BlockedUnlockPickup (zero drop 0.790 against 0.891; *Results*,
*Second training seed*).

Limits of this verdict:

- **Our checkpoints, not the authors'.** No checkpoint is released. We trained seeds 0 and 1 with the release trainer
  on the released histories, so the result is about the claim's mechanism on a policy trained the authors'
  way, not about their weights. The claim card's "authentic checkpoint" condition is not met.
- **Evaluator parity with the archived evaluator** cannot be checked (Deviation 8). The release evaluator
  was used.
- **Two training seeds** (the paper: one). Both verify, so the result is not particular to seed 0. Two seeds do
  not give an estimate of the variation between training seeds, and the seed comparison is descriptive.
- **"Continued write-back."** The claim reads the drops as reliance on token content *and* continued
  write-back. Our data support reliance on token content. The frozen_final control shows that, on both
  seeds' checkpoints, a constant high token from step 0, with no write-back, does as well as normal write-back. The
  frozen drop is explained by freezing at a low first prediction, not by the absence of later updates.

## Re-running

```bash
# Decision rule and table from the committed evaluator JSON only (seconds, CPU, no download):
python scripts/aggregate.py results/eval/seed0 /tmp/cvicrl-check    # needs numpy and scipy
python scripts/aggregate.py results/eval/seed1 /tmp/cvicrl-check1   # the same for the second training seed
# Full reproduction on an x86 CUDA machine (~22 GB download, ~10 h on one GPU, 64 GB RAM):
./run.sh                                   # setup, data, train, eval, aggregate (training seed 0)
SEEDS=1 ./run.sh                           # the same for the second training seed (another ~10 h)
# Evaluation of our published checkpoints only (no training data, no training; about 1.4 h on one T4):
STAGES="setup fetch eval aggregate" OUT=/tmp/cvicrl-x86 RESULTS=/tmp/cvicrl-x86/results \
  LOGS=/tmp/cvicrl-x86/logs ./run.sh
# The x86 check from the traces in the Hub dataset (CPU, about 35 s with the downloads; numpy, scipy, huggingface_hub):
python scripts/compare_x86.py --x86-traces hub --ours-traces hub --out /tmp/cvicrl-x86-check
# Smoke test of the chain (minutes, after the data stage):
STAGES="train eval aggregate" MAX_BATCHES=20 EPOCHS=1 EVAL_EPOCH=1 NUM_STEPS=200 \
  OUT=/tmp/cvicrl-smoke RESULTS=/tmp/cvicrl-smoke/results LOGS=logs/smoke ./run.sh
```

Without the trace `.npz` files, `aggregate.py` skips the token-state checks; the gate, the four cells and
the verdict need only the JSON. The smoke test was run locally (`logs/smoke/`, with `LOCAL_GUARD=1`).
The first two attempts failed after all evaluations had finished (`driver_try1_FAILED_aggregate.log`,
`driver_try2_FAILED_plot.log`). The cause: 200 steps leave arms with no completed episode, and
`aggregate.py` and `plot_results.py` did not handle a null AER. Both now do, and the gate marks such
arms as failing. The third attempt (`driver_try3.log`) completed and gave "inconclusive (gate failed)",
as expected for a 20-batch model. The fix leaves `results/seed0/summary.json` byte-identical.

The `fetch` stage (added 4 Dec, not in the default stages) replaces `data` and `train`. It downloads our two
epoch-15 checkpoints from [chans/cvicrl-minigrid-seed0](https://huggingface.co/chans/cvicrl-minigrid-seed0) at
revision `508db86` into `$OUT/train/seed0/<task>/epoch_15.pt`, where the eval stage reads them, and stops if a
SHA-256 differs from the ones under *Results*. Without the training files, `aggregate.py` still needs the
training token range (`--data-root`, used for the token-range fields of the token checks; the gate, the cells
and the verdict do not use it). `fetch` copies the JSON that `make_val_split.py` wrote during our data stage,
committed as `logs/download/val_split_<task>.log`, to `$DATA/MiniGrid/<task>/val_last1000.pkl.json`, unless the
data stage has written it. The default stages and the reported results are unchanged. Chain test on the local
CPU (4 Dec, GPU hidden, `STAGES="fetch eval aggregate" NUM_STEPS=200`, `logs/smoke_fetch/cpu/`): both checkpoint
SHA-256 match, all 12 arms, the aggregation and the figures ran in 6 min. The write-back rule is exact in all 12
traces, and the gate fails, as it should at 200 steps. The same chain on the local GPU with `LOCAL_GUARD=1` (5 Dec,
after the FB runs had ended; `logs/smoke_fetch/gpu/`) ran in 2 min 14 s, each arm in its own unit through
`scripts/local_launch.sh`. It gave the same outcome: both SHA-256 match, the write-back rule is exact in all 12
traces, and the gate fails. Each job peaked at 1.6 GiB of host memory and 0.5 GiB of CUDA memory, and available memory
stayed above 105 GiB. The 200-step AERs differ from the CPU run's because the actions are drawn on another
device.

### x86 check: plan (fixed before the x86 evaluation)

**Why.** Judges re-run on x86. Our runs used the local aarch64 GPU with torch 2.7.1+cu128, while `env/setup.sh`
gives x86 machines the authors' torch 2.6.0 (CUDA 12.4 wheel), a path that had not been run. The evaluation of
our published checkpoints decides the verdict and needs no retraining, so it is re-run on x86 in that environment.

**Setup.** Modal (`modal_app.py`), one T4 per task: Turing is supported by the CUDA 12.4 build, and it has no
TF32, so the maths stays float32. The image follows the public instructions: our repository at commit `07e3181` (the fetch stage),
then `STAGES=setup ./run.sh` (author code at `8b3b44e`, `env/setup.sh`: Python 3.9.15 from uv, torch 2.6.0 from
the CUDA 12.4 index, the author pins). Each task runs `STAGES="setup fetch eval" TASKS=<task> ./run.sh` with the
settings of the reported results (20 streams, 8,000 steps, epoch 15, all six arms: normal, zero, frozen; normal
with torch seeds 1 and 2; frozen_final, held at the last token of the x86 normal trace). A CPU container then runs
`STAGES="fetch aggregate" ./run.sh` on both tasks. The x86 output stays apart from the reported results:
`results/eval/seed0_x86/`, `results/seed0_x86/`, the comparison in `results/x86_check/`, logs, pip freeze,
`nvidia-smi` and `lscpu` in `logs/x86/`. Before the full run: the authors' tests (`pytest -q tests`) and a timing
run on the same image, then a cost estimate here and the user's approval.

**Comparison** (`scripts/compare_x86.py`, committed with this plan; it reads both result sets and both sets of
traces). We do not assume that the x86 trajectories are bit-identical to ours: one different sampled action
changes the rest of a stream. If they are, the script reports it.

| Level | What is compared | Agreement | Disagreement |
|---|---|---|---|
| Exact | SHA-256 of both downloaded checkpoints (the fetch stage stops otherwise, and every x86 evaluator JSON records it); the write-back rule in all 12 x86 traces: written token = max(0, running max of the raw prediction) under normal, 0 under zero, max(0, v̂_0) under frozen, the preset under frozen_final (`np.array_equal`, `aggregate.token_checks`) | equal, and exact in all 12 | any difference |
| Close | v̂_0, the first raw prediction, in each of the 20 streams per task, x86 against our trace: the model sees the same first observation and context on both machines | \|difference\| ≤ **1e-5** in all 40 streams | any stream above 1e-5 |
| Same conclusion | the gate on both tasks, the four cell outcomes and the verdict, all from `aggregate.py` | the gate passes and all four cells give our outcome (holds), verdict *verified* | any change |
| Within noise | AER per arm, x86 minus ours | normal arms (torch seeds 0, 1, 2): \|Δ\| ≤ **0.0045** (3 × 0.0015, the largest range of our normal arm over torch seeds); zero, frozen, frozen_final: \|Δ\| ≤ **2 SE**, SE = sample SD of our 20 per-stream AER / √20 | larger |

The 2 SE thresholds are 0.063 / 0.133 / 0.0074 (SimpleCrossingS9N3 zero / frozen / frozen_final) and 0.043 /
0.110 / 0.0079 (BlockedUnlockPickup). The SE over streams includes the spread between layouts, which the two runs
share (same stream seeds), so it is a generous yardstick. Basis for the v̂_0 tolerance: computed on the CPU in
float32, v̂_0 differs from our GPU traces by at most 4.2e-7 (SimpleCrossingS9N3) and 1.8e-7
(BlockedUnlockPickup) (`scripts/v0_cpu_check.sh`, `logs/x86/v0_cpu_check.log`). 1e-5 is about 25 times that,
and still float32 scale (one float32 step at 0.5 is 6e-8). Also reported, with no rule: whether the traces are
bit-identical, the first step at which the raw predictions differ, and how many streams have the same episode
returns. A disagreement at any level would be reported here as a finding. It would not change the verdict, which
comes from the reported runs under the rule fixed in `6ec48a6`.

**x86 probes (4 Dec, Modal T4, image from `07e3181`).**

- Probe 1 (`logs/x86/probe1_no_libgl/`). `STAGES=setup ./run.sh` built the environment in 69 s: Python 3.9.15,
  torch 2.6.0+cu124, CUDA 12.4, cuDNN 9.1. But `pytest -q tests` failed at collection, and the frozen_final arm
  of the smoke run failed at import, both on `libGL.so.1` (*Environment*).
- Probe 2 (`logs/x86/probe2/`), with `libgl1` and `libglib2.0-0` added to the image: the authors' tests give
  **62 passed**, fetch found both SHA-256 matching, and the 200-step chain (12 arms, aggregation, figures) ran in
  6 min.
- The pip freeze ([`env/freeze-x86_64.txt`](env/freeze-x86_64.txt)) equals the aarch64 one except for torch
  2.6.0+cu124, triton 3.2.0 and the nvidia packages, and three unpinned dependencies resolved at a later date
  (setuptools, sympy, wcwidth).
- Timing, normal arm, 20 streams, both tasks, both probes: 400 steps took 22.3–22.7 s and 1,200 steps 61.3–64.1 s.
  That is about 0.05 s per step once the 400-step context is full, so **about 6.7 min per 8,000-step arm**, the
  same as our GPU running alone.
- Estimate for the full evaluation: 6 arms per task is about 41 min. One T4 per task runs in parallel, then the
  aggregation runs on the CPU. Per container: T4 $0.59/h, plus 2 CPUs (billed at about twice the request in
  earlier runs) $0.19/h, plus 8 GiB $0.06/h, which is $0.84/h. Two containers of about 45 min come to about $1.3.
  With T4's run-to-run variation (about 15% in earlier runs) and idle time, **about $1.5**, with a hard stop at
  $2.5.

### x86 check: result (4 Dec)

**The verdict re-runs on x86 in the judges' environment with the same numbers.** `modal run modal_app.py::full`
ran `STAGES="setup fetch eval" TASKS=<task> ./run.sh` on two T4s (43.7 and 41.9 min) with the settings of the
reported results. `STAGES="fetch aggregate" ./run.sh` then ran on a CPU container (8 min). Outputs:
`results_x86/eval/seed0/` and `results_x86/seed0/`, the layout of `RESULTS=results_x86 ./run.sh`. The plan named
`results/eval/seed0_x86/`, `results/seed0_x86/` and `results/x86_check/`. After the run they were moved out of
`results/`, because `scripts/check_explainer.py` treats any change under `results/` as a changed input of the
explainer, and the explainer was to stay as it is. Logs, pip freeze (the same as `env/freeze-x86_64.txt`),
`nvidia-smi` and `lscpu` in `logs/x86/full/`. The comparison was written by `python scripts/compare_x86.py
--x86-traces <x86 traces> --ours-traces hub`, which downloads our traces from the dataset at a pinned revision.
Its output: [`results_x86/compare.md`](results_x86/compare.md) and `compare.json`. The x86 traces are in the
Hub dataset under `eval/seed0_x86/` (dataset commit `65cc0c1`), and `--x86-traces hub --ours-traces hub`
reproduces both files byte for byte from the Hub alone.

| Level (plan above) | Result | Plan's outcome |
|---|---|---|
| Exact | both checkpoint SHA-256 match in all 12 arms; write-back rule exact in all 12 x86 traces | agrees |
| Close | v̂_0 within **3.3e-7** (SimpleCrossingS9N3) and **1.8e-7** (BlockedUnlockPickup) of ours in every stream (tolerance 1e-5); the same v̂_0 in every x86 arm | agrees |
| Same conclusion | gate passes on both tasks, all four cells hold, verdict *verified (for our checkpoint)* | agrees |
| Within noise | AER x86 minus ours **= 0 exactly** in all 12 arms (yardsticks 0.0045 and 2 SE) | agrees |

**Everything that is scored is identical, though the floats are not.**

- In all 240 streams (12 arms × 20), the x86 list of episode returns equals ours. `results_x86/seed0/summary.md`
  is byte-identical to `results/seed0/summary.md`, so every AER, drop and interval equals the reported one.
- The raw value predictions are not bit-identical: they differ at float level from step 0 in every arm. The
  largest difference is 1.3e-5, above 1e-5 at only 5 steps, all in the SimpleCrossingS9N3 normal arm, the first
  at step 91. The token statistics in `summary.json` differ by at most 3.6e-7, and none of its counts differ.
- Differences that small mean the contexts were the same: one different action or observation would change the
  predictions by far more. So no sampled action changed. `torch.multinomial` draws them on the GPU from the same
  torch seed, and probability differences of about 1e-6 moved none of the 1.92 million draws (2 tasks × 6 arms ×
  20 streams × 8,000 steps) across a category boundary.

We had not assumed this. It holds for this T4 and torch 2.6.0+cu124 against our GB10 and torch 2.7.1+cu128. On
another GPU or build the draws may diverge, and then the plan's noise yardsticks are the test.

**Modal cost** (billing report, app `cvicrl-2509-23209-x86`): the full run billed **$1.06** (T4 $0.80, CPU $0.15,
memory $0.10; estimate $1.5), and the two probes $0.14, so **$1.19** for the x86 check in all. CPU and memory
were billed at about the requested amounts (2 CPUs, 8 GiB), not at the double rate seen for CPU-only containers
in earlier runs.

**Uploads** (4 Dec, each approved by the user):

- Hub dataset commit `65cc0c1`: `eval/seed0_x86/` and one card line.
- Model repo commit `7e56141`: the card's x86 line only; the checkpoints are unchanged.
- Space commit `a357228`: a full sync of the paper folder. It also carried explainer files and README text that
  other sessions had committed but not yet uploaded.

## Artifacts

- Run script: `run.sh` (stages setup, data, fetch, parity, train, eval, aggregate). On an x86 CUDA machine,
  `./run.sh` runs setup, download, training of both tasks, all evaluation arms and the aggregation with the
  settings reported here (about 10 h on one GPU; 64 GB RAM is enough with the default uint8 loader).
- Environment: `env/` (`setup.sh`, `requirements.txt`, `freeze-aarch64.txt`, `freeze-x86_64.txt`)
- Helper scripts: `scripts/` (uint8 loader, validation split, parity check, aggregation and decision rule,
  frozen_final control, figures, local launch with memory caps and watchdog, log scrubbing)
- Results: `results/seed0/` (summary, figures), `results/eval/seed0/` (evaluator JSON per arm, per-stream
  episode returns), `results/train/seed0/` (training metrics and run manifests), `results/loader_parity.json`;
  the same three folders with `seed1` for the second training seed
- x86 check (4 Dec): `modal_app.py` (Modal image and runs), `scripts/compare_x86.py`, `results_x86/` (evaluator
  JSON, summary, figures, comparison), `logs/x86/` (both probes and the full run)
- Logs: `logs/` (scrubbed of machine paths; every job's log and memory trace)
- Checkpoints (`epoch_*.pt`) and evaluation traces (`.npz`, raw critic prediction and written token per
  step and stream): epoch-15 checkpoints and all traces of both training seeds in
  [datasets/chans/cvicrl-minigrid-table11-repro](https://huggingface.co/datasets/chans/cvicrl-minigrid-table11-repro); epochs 1–14 kept locally only
- Space and Hub dataset staging: `scripts/stage_hub.sh SPACE DATASET` assembles both folders in `local/hub/`
  (Space page `hub/index.html`, dataset card `hub/dataset_card.md`) and fails if a private string remains
- Agent trace: [chans/neurips26-repro-traces · 6fd7de92.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/6fd7de92.jsonl) (the full Claude Code
  session, tool calls included; home path, username, machine name and account metadata removed)
- Agent trace of the award entries (model repo and explainer Space): [chans/neurips26-repro-traces · dd6129c0.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/dd6129c0.jsonl)
- Agent trace of the one-screen explainer (Claude Code): [chans/neurips26-repro-traces · 5798c7a1.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/5798c7a1.jsonl)
- Agent trace of the explainer's three-click guide (Claude Code): [chans/neurips26-repro-traces · 953186d6.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/953186d6.jsonl)
- Agent trace of the x86 check (Claude Code): [chans/neurips26-repro-traces · d12703ff.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/d12703ff.jsonl)
- Agent trace of the second training seed (seed 1; Claude Code): [chans/neurips26-repro-traces · 84cca3ad.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/84cca3ad.jsonl)
- Agent trace of the pre-registration section: [chans/neurips26-repro-traces · e6a0339a.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/e6a0339a.jsonl) (the same Claude
  Code session did this for 2605.27946 and 2605.25267)
- Agent trace of the page polish (explainer footer and tags, `license: mit` on the Space card; the same Claude Code
  session did this for 2605.05755 and 2508.18741): [chans/neurips26-repro-traces · 48ad2d37.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/48ad2d37.jsonl)
- Agent trace of the UI pass (stream dots and value labels in `aer_by_arm`, training-maximum line in
  `token_traces`, explainer hover linked across charts, normal reference line, labelled start pictures,
  `frozen_final` bars, shared page style; Claude Code, the same session did this for the other four pages): [chans/neurips26-repro-traces · 75e34782.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/75e34782.jsonl)
- Run dashboard (Trackio): [project `2509_23209-cvicrl`](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2509_23209-cvicrl&smoothing=0&run_filter=%5Eeval%2FSimpleCrossingS9N3%2F%28normal%7Czero%7Cfrozen%29%2Fts0%2F): for each of the two training seeds, the training losses of its checkpoints and the episode returns of all 240 evaluation streams (484 runs); opens on the Table 11 arms of SimpleCrossingS9N3 for training seed 0, 20 streams each. Training seed 1 was added on 8 Dec under run names that start with `seed1/`: [the same arms for seed 1](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2509_23209-cvicrl&smoothing=0&run_filter=%5Eseed1%2Feval%2FSimpleCrossingS9N3%2F%28normal%7Czero%7Cfrozen%29%2Fts0%2F). Values imported
  from the committed files and checked one by one ([`dashboard/`](https://github.com/goodboychan/hf-neurips-repro/blob/main/dashboard/README.md)). Agent trace of the dashboard
  (Claude Code, the same session built it for all five papers): [chans/neurips26-repro-traces · 2c06199c.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/2c06199c.jsonl)
- HF Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209
- Open checkpoints (model repo, CC BY 4.0): [chans/cvicrl-minigrid-seed0](https://huggingface.co/chans/cvicrl-minigrid-seed0),
  the two epoch-15 checkpoints (same SHA-256 as in the dataset) with a model card generated from the result files
  (`hub/model_card.md`, `scripts/make_model_card.py`, staged by `scripts/stage_model_repo.sh`). The card's commands
  were run word for word in a fresh folder, before the upload with a local copy and after it with the Hub download
  (`scripts/test_model_card.py`; `results/model_card_test*.json`, `logs/card_test/`).
- Explainer Space for a general audience: [spaces/Neurips-2026-MLIntern-Repro/cvicrl-explainer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/cvicrl-explainer).
  Since 4 Dec the Space opens on **one screen** (`explainer/index.html`, `explainer/note.js`; data
  `note_sc.json` / `note_bup.json`): how the value token is written back (the running maximum of the critic's
  guesses), what zero and frozen do to the score, and whether the updates or the level matter (frozen_final, shown
  as "held high"). The reader picks the task, the arm and one of the 20 runs, and reads every move of that run's
  trace. The earlier six-section page is kept as `walkthrough.html`. `scripts/build_explainer.py` builds both from
  the result files and traces. `scripts/check_explainer.py` re-derives every value and asserts each statement the
  one-screen page makes about the data. `scripts/check_explainer_browser.py` checks height, sideways scroll,
  controls and console errors at 1366 × 768 and 390 × 844, locally and on the live Space (Space commit
  `4be249e`, built from GitHub commit `bf89ee5`; `logs/explainer/onescreen_*.log`). A guide of three step buttons
  above the controls ("Set the note to 0", "Hold it high", "Updates or level?") sets the controls on SimpleCrossing
  and the run nearest the 20-run averages, and rings the card that answers each step; `check_explainer.py` asserts
  its sentences on the data and `check_explainer_browser.py` clicks each step, locally and on the live Space (Space
  commit `0bf3171`, built from GitHub commit `792648b`; `logs/explainer/guide_*.log`). The walkthrough's
  clips are an illustrative CPU rollout (`scripts/render_episodes.py`). Walkthrough UI pass (3 Dec): the note chart and the episode chart share one hover position
  (pointer, touch drag or arrow keys), zero / frozen / frozen_final keep the same run's normal curve as a faint
  dashed line, the start pictures are labelled (agent, what it sees, and the ball, key, door and box in the order
  the agent needs them), and the paper-vs-ours bars include frozen_final as "not in the paper"
  (`logs/explainer/build_check.log`)
