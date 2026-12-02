# Context Value Informed In-Context Reinforcement Learning

- arXiv: https://arxiv.org/abs/2509.23209v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2509.23209
- Authors: Wenhao Zhang, Shao Zhang, Xihuai Wang, Yang Li, Ying Wen
- Status: **planned**
- Agent: Claude Code
- Compute: local GPU workstation (released histories are 11 GB per task; the loader needs about 40 GB of RAM per task)

## Claim (from the hackathon claim list)

> Zeroing or freezing the deployed value-token feedback sharply reduces returns of the same pretrained CV-ICRL policy, supporting reliance on token content and continued write-back.

Source in the paper: Table 11

## Reproduction details (from the claim list)

- **Metric**: Per-stream mean complete-episode return then equal 20 stream aggregation/population SD. Also preserve raw critic output versus actual fed token traces; intervention relies on running maxima, not writing each instantaneous raw prediction.
- **The paper reports**: Table 11 normal/zero/frozen AER: SimpleCrossingS9N3 .942 ± .020/.090 ± .152/.286 ± .296; BlockedUnlockPickup .936 ± .027/.097 ± .124/.241 ± .219. Dispersion is population SD over 20 streams. These values differ from the main-table reference because this is a separate 8,000 step intervention setup.
- **Counts as reproduced if**: Requires authentic checkpoint and historical evaluator/intervention parity, then independently verified token-state behavior and complete returns under all three arms. Calibrate stochastic scoring and valid-alternative controls before publication; no executed reproduction exists.
- **Author code**: https://github.com/Bluixe/CV-ICRL (pinned at commit 8b3b44e85ef652678691dba3c4c0a5912b8f1207); https://huggingface.co/datasets/bluixe/CV-ICRL (pinned at commit fefa021a1692670c991f3d63b80412ef2057babc)
- **Compute the authors report**: Table 13 original experiments one RTX 3090 24 GB. MiniGrid Stage 1 PPO 24 h per task type, Stage 2 ICRL 8 h per method/task type; six task types and four methods contribute 144 + 192 GPU-hours. Study total 512 GPU-hours excludes added baselines, supervision, deployment interventions and tuning. Some additions use RTX 4090.

## Notes from reading the author code (pinned commit)

- Training entry point: `train_cv_minigrid.py --method cv` (H 400, 4-layer/4-head/256-dim GPT-2 with a small
  CNN image encoder, 15 epochs, batch 32, lr 1e-3, seed 0); evaluation and the Table 11 interventions:
  `scripts/run_minigrid_feedback.sh CHECKPOINT ENV OUT` runs `eval_cv_minigrid.py` with `--condition
  normal|zero|frozen`, 20 tasks (seeds 0-19), 8,000 steps, and writes per-task JSON plus a trace `.npz`.
- The release has no checkpoints and no validation histories (the Hub dataset holds training histories only),
  but `train_cv_minigrid.py` requires `--val-data`. A stand-in validation file is needed and goes under
  *Deviations*; our policy is trained by us, not the authors' checkpoint that the claim card refers to.
- Each MiniGrid training file is 170,000 x 400 steps (observations uint8, 11.15 GB). `MinigridDataset`
  converts the whole array to float32 in memory: about 40 GB resident and about 60 GB at peak while loading,
  per task. One epoch is 5,313 batches of 32.
- The authors report 8 h of stage-2 training per task on one RTX 3090; the model is small, so memory and data
  loading, not GPU size, decide where this runs.

## Plan

Task for the Claude Code session: [`task.md`](task.md).

- [ ] Download the released MiniGrid trajectories for SimpleCrossingS9N3 and BlockedUnlockPickup.
- [ ] Train the stage 2 CV-ICRL policy for both tasks (no checkpoint is released; stage 1 PPO is skipped because its trajectories are released).
- [ ] Run the 8,000-step intervention with normal / zero / frozen value-token arms over 20 streams; keep raw critic outputs and fed tokens.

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
