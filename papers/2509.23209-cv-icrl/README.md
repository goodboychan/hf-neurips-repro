# Context Value Informed In-Context Reinforcement Learning

- arXiv: https://arxiv.org/abs/2509.23209v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2509.23209
- Authors: Wenhao Zhang, Shao Zhang, Xihuai Wang, Yang Li, Ying Wen
- Status: **in progress**: setup, data, loader parity and timing done; decision rule fixed; training not started
- Agent: Claude Code
- Compute: local GPU workstation (NVIDIA GB10, aarch64); no Modal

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
  `env/freeze-aarch64.txt`.
- Added to the author pins: `pandas==2.2.3` and `cloudpickle==3.1.1` (dependencies of the vendored SB3, which
  the author requirements leave out; SB3 fails to import without pandas) and `huggingface_hub==0.36.0` (for
  the authors' `download_data.py`).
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

## Plan

Task for the Claude Code session: [`task.md`](task.md).

- [x] Read the author code at the pinned commit and the paper's Table 11 setup (above).
- [x] Pinned environment; author unit tests and smoke run.
- [x] Download the released MiniGrid trajectories for SimpleCrossingS9N3 and BlockedUnlockPickup; SHA-256 checked.
- [x] Validation stand-in; uint8 loader with bit-identical parity check.
- [x] Timing run and cost estimate.
- [x] Decision rule fixed and committed.
- [ ] Train the stage 2 CV-ICRL policy, seed 0, both tasks (no checkpoint is released; stage 1 PPO is skipped because its trajectories are released).
- [ ] Run the 8,000-step intervention with normal / zero / frozen value-token arms over 20 streams; keep raw critic outputs and fed tokens; normal with 2 more torch seeds; frozen_final control.
- [ ] Optional (user's call): a second training seed per task.
- [ ] Write-up, Space and Hub dataset (user's call before creating or uploading).

## Deviations from the paper

1. **Our own checkpoint.** No checkpoint is released, so the policy is trained by us with the release
   trainer on the released training histories. The claim card asks for the authors' checkpoint; we test the
   claim's mechanism on a policy trained with their code and data, not on their weights.
2. **Validation stand-in**: last 1,000 rows of each training file; validation losses are in-sample.
3. **Checkpoint epoch**: not stated for Table 11; we use epoch 15 (the release README's example).
4. **Local torch 2.7.1+cu128** instead of 2.6.0 (aarch64 / GB10); the x86 environment pins 2.6.0.
5. **uint8 loader** for training (bit-identical batches, checked above). `LOADER=author ./run.sh` uses the
   author loader.
6. **Evaluation arms one process each**: `run.sh` runs the three arms with the same command line as
   `scripts/run_minigrid_feedback.sh` (pinned commit) but one arm per process, so each local run goes
   through the CUDA cap; `--torch-seed` is passed explicitly (0 for the Table 11 arms, as the script's default).
7. **Scale**: one training seed (0) per task, as the paper; a second seed is optional.

## Results

_Pending._

| Quantity | Paper | Ours | Notes |
|---|---|---|---|

## Verdict

_Pending_ (verified / falsified / inconclusive, with a short reason)

## Artifacts

- Run script: `run.sh` (stages setup, data, parity, train, eval, aggregate)
- Environment: `env/` (`setup.sh`, `requirements.txt`, `freeze-aarch64.txt`)
- Helper scripts: `scripts/` (uint8 loader, validation split, parity check, aggregation and decision rule,
  frozen_final control, local launch with memory caps and watchdog, log scrubbing)
- Logs: `logs/` (scrubbed of machine paths)
- Agent trace: _TBD (Hub dataset)_
- HF Space: _TBD_
