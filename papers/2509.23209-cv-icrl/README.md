# Context Value Informed In-Context Reinforcement Learning

- arXiv: https://arxiv.org/abs/2509.23209v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2509.23209
- Authors: Wenhao Zhang, Shao Zhang, Xihuai Wang, Yang Li, Ying Wen
- Status: **planned**
- Agent: Claude Code
- Compute: Local GPU (released trajectories are ~11 GB per task)

## Claim (from the hackathon claim list)

> Zeroing or freezing the deployed value-token feedback sharply reduces returns of the same pretrained CV-ICRL policy, supporting reliance on token content and continued write-back.

Source in the paper: Table 11

## Reproduction details (from the claim list)

- **Metric**: Per-stream mean complete-episode return then equal 20 stream aggregation/population SD. Also preserve raw critic output versus actual fed token traces; intervention relies on running maxima, not writing each instantaneous raw prediction.
- **The paper reports**: Table 11 normal/zero/frozen AER: SimpleCrossingS9N3 .942 ± .020/.090 ± .152/.286 ± .296; BlockedUnlockPickup .936 ± .027/.097 ± .124/.241 ± .219. Dispersion is population SD over 20 streams. These values differ from the main-table reference because this is a separate 8,000 step intervention setup.
- **Counts as reproduced if**: Requires authentic checkpoint and historical evaluator/intervention parity, then independently verified token-state behavior and complete returns under all three arms. Calibrate stochastic scoring and valid-alternative controls before publication; no executed reproduction exists.
- **Author code**: https://github.com/Bluixe/CV-ICRL (pinned at commit 8b3b44e85ef652678691dba3c4c0a5912b8f1207); https://huggingface.co/datasets/bluixe/CV-ICRL (pinned at commit fefa021a1692670c991f3d63b80412ef2057babc)
- **Compute the authors report**: Table 13 original experiments one RTX 3090 24 GB. MiniGrid Stage 1 PPO 24 h per task type, Stage 2 ICRL 8 h per method/task type; six task types and four methods contribute 144 + 192 GPU-hours. Study total 512 GPU-hours excludes added baselines, supervision, deployment interventions and tuning. Some additions use RTX 4090.

## Plan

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
