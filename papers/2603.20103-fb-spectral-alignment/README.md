# Spectral Alignment in Forward–Backward Representations via Temporal Abstraction

- arXiv: https://arxiv.org/abs/2603.20103v5
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2603.20103
- Authors: Seyed Mahdi Basiri Azad, Jasper Hoffmann, Iman Nematollahi, Hao Zhu, Abhinav Valada, Joschka Boedecker
- Status: **planned**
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

- [ ] Clone the author repo at the pinned commit; continuous Four-Rooms, state observations.
- [ ] Core comparison: k = 1 vs k = 10 at gamma = 0.95, d = 100, 5 seeds each.
- [ ] Stronger k = 1 baselines: d in {25, 400} and gamma in {0.9, 0.99, 0.999}, 5 seeds each.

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
