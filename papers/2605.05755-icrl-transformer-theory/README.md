# Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement

- arXiv: https://arxiv.org/abs/2605.05755v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.05755
- Authors: Haodong Liang, Lifeng LAI
- Status: **in progress** (agent: ML Intern)
- Compute: CPU only, on a Hugging Face Jobs CPU flavor (authors: ~2 min per SARSA run, ~3 min per actor-critic run to K=5000)

## Claim (from the hackathon claim list)

> Table 1 reports cosine similarities rounded to 1.000 for both effective blocks at K=5000 in SARSA and actor-critic. This means numerical agreement to displayed precision up to scale, not exact equality.

Source in the paper: Table 1, page 33 (Appendix K.2)

## Reproduction details (from the claim list)

- **Metric**: Cosine similarity <A, A>_F / (||A||_F ||A||_F) between learned and analytical blocks (higher is better; 1 = exact member of the construction family). Single run per K; no seeds or error bars reported.
- **Compared against**: Learned effective blocks (P12, V-bar21) vs. the closed-form constructions in Eq. (5) (SARSA) and Eq. (15) (actor-critic), across training budgets K = 100, 500, 1,000, 5,000
- **The claim is falsified if**: Re-training with the stated setup at K = 5,000 gives a cosine similarity clearly below 1 (for example below 0.99) for any of the four blocks. The claim is also refuted if the result depends on the seed, or if the similarity does not increase with K.
- **Author code**: https://github.com/harris-liang/Transformer-in-context-RL (pinned at commit e9ad857a9603f89f69fa47a40bae45d4cc4757db)
- **Compute the authors report**: Pinned author README reports Apple M5 MacBook Pro 16 GB, approximately 28 minutes training and 5 minutes evaluation for its whole release. Saved receipt totals 1658.36 s/319.41 s; selected four-budget block sweep is not separately costed.

## Plan

The task given to ML Intern is in [`ml_intern_task.md`](ml_intern_task.md).

- [ ] Train from scratch at the pinned commit (the notebook re-reads the authors' saved `runs/2026-11-06` unless the output directory is new).
- [ ] SARSA and actor-critic to K = 5000, seed 2 (paper) plus seeds 0, 1, 3, 4; cosine of P12 and V21 at K = 100, 500, 1000, 5000.
- [ ] Least-squares scale factor of each learned block against the closed-form construction.
- [ ] Held-out returns (100 test MDPs) for the K = 5000 checkpoints.
- [ ] Compare with the paper's Table 1 and with the authors' saved `metrics.json`.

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
- Agent trace: _TBD (ML Intern "Publish Trace")_
- HF Space: _TBD_
