# Latent Q-Barrier Shielding for Safe In-Context Reinforcement Learning

- arXiv: https://arxiv.org/abs/2605.25267v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.25267
- Authors: Minjae Kwon, Amir Moeini, Shangtong Zhang, Lu Feng
- Status: **planned**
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

## Plan

- [ ] Clone the author repo at the pinned commit; build the SafeDarkRoom pipeline.
- [ ] Train SCARED and SCARED + soft Q-Barrier with the same schedule; evaluate both on the 100 OOD tasks (return and cost per in-context episode).
- [ ] Repeat over several training seeds (the paper reports no training-seed variation).
- [ ] Time one run locally, estimate the Modal cost, then run the official seeds on Modal.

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
