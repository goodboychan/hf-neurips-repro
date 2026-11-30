# ROTATE: Regret-driven Open-ended Training for Ad Hoc Teamwork

- arXiv: https://arxiv.org/abs/2505.23686v4
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2505.23686
- Authors: Caroline Wang, Muhammad Arrasy Rahman, Benjamin Nativi, Johnny Liu, Jiaxun Cui, Yoonchang Sung, Peter Stone
- Status: **dropped** (5-paper limit; 2605.27946 took the fifth slot)
- Agent: Claude Code
- Compute: Decide after timing the other papers

## Claim (from the hackathon claim list)

> ROTATE achieves stronger normalized cooperation with the source unseen LBF teammates than the compared AHT/UED methods under the documented training/evaluation protocol.

Source in the paper: Figure 3

## Reproduction details (from the claim list)

- **Metric**: For each ego seed and fixed held-out teammate/task, average percent_eaten over 64 episodes, then compute raw and commonly normalized means. Source 95% stratified bootstrap resamples training seeds within each fixed teammate/evaluation task, using rliable; do not resample episodes or treat teammates as newly drawn training seeds. Preserve raw percent_eaten; CIs are not significance tests.
- **The paper reports**: Appendix B Table 3 raw LBF percent-eaten means [95% CI]: ROTATE 89.5 [88.9,90.1], Minimax 19.0 [18.4,19.7], COLE 82.5 [81.7,83.4], PAIRED 63.8 [62.8,64.8], FCP 77.9 [77.0,78.8], BRDiv 77.2 [76.2,78.1], CoMeDi 85.8 [85.1,86.6]. Figure 3a normalized LBF values remain qualitative here, with ROTATE highest; raw targets and normalized targets are distinct.
- **Counts as reproduced if**: Recover complete source artifacts and reproduce the full LBF normalized/raw comparison and top-performing ROTATE relationship with the source bootstrap procedure. No numeric margin or tolerance is supplied; artifact plot regeneration alone does not validate independent retraining.
- **Author code**: https://github.com/carolinewang01/rotate (pinned at commit e3635a10b1257e2ba76bd65d6c612d7c81e853ca); https://huggingface.co/datasets/carolinewang01/rotate (pinned at commit 96d002ea5f9f5f6c3e12c0831d0096c9ea209545)
- **Compute the authors report**: Appendix H.2 servers each have two Xeon Gold 6342 CPUs (24 cores, two threads per core) and four A100 GPUs with 81920 MiB VRAM each. JAX experiments parallelize seeds; paper says each method took roughly 4–6 hours wall time.

## Plan

- [ ] Candidate only: decide after the first papers are timed.
- [ ] Recover the released artifacts and retrain ROTATE and the AHT/UED baselines on LBF; evaluate with the source bootstrap protocol.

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
