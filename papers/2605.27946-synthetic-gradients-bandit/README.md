# Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency

- arXiv: https://arxiv.org/abs/2605.27946v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.27946
- Authors: Yibo Jacky Zhang, Zeyu Tang, Sanmi Koyejo
- Status: **next** (after 2605.05755)
- Agent: ML Intern
- Compute: Hugging Face Jobs, CPU first (MNIST, 5-layer width-200 SparseNet, 1000 steps per run; authors give no runtime)

## Claim (from the hackathon claim list)

> On the MNIST contextual bandit with noisy rewards, a SparseNet trained with synthetic gradient propagation (fixed λ = 0.5, same samples and learning rate as backprop) reaches a higher clean evaluation reward than the same SparseNet trained with backpropagation at every checkpoint: 0.474 ± 0.0065 vs. 0.363 ± 0.0091 at step 600 and 0.602 ± 0.027 vs. 0.521 ± 0.02 at step 1000. Its per-sample gradient-estimation MSE is about 18x lower at step 1000 (21.0 ± 0.73 vs. 380 ± 15, ×10^-3).

Source in the paper: Table 4 (Appendix K.1), page 34

## Reproduction details (from the claim list)

- **Metric**: Evaluation reward on clean labels (higher is better) and per-sample gradient-estimation MSE ×10^-3 (lower is better); ± is the standard error of the mean over 3 seeds
- **Compared against**: SparseNet sgprop (λ = 0.5, synthetic-gradient predictors trained on the same batch as the policy) vs. SparseNet backprop, same architecture, learning rate 1e-3, 1000 steps
- **The claim is falsified if**: When rerun under the same settings, sgprop's evaluation reward at steps 400-1000 is not higher than backprop's by more than the combined SEMs, or sgprop's gradient-estimation MSE is not clearly below backprop's.
- **Author code**: https://github.com/jackyzyb/sgprop (pinned at commit fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c)
- **Compute the authors report**: Selected hardware,walltime,peak memory and storage were not scoped in inspected paper passages. Sparse synthetic gradients add predictor updates and per-example MSE evaluation; same training samples do not imply equal FLOPs. No training or profiling performed.

## Plan

The task given to ML Intern is in [`ml_intern_task.md`](ml_intern_task.md).

- [ ] Use the MSE ablation (`exp-mnist-bandit/ablations/mse/`), which produces Table 4, with the settings of its sweep script (they differ from `train.py` defaults).
- [ ] backprop and `sg_same` (fixed lambda 0.5, policy lr 1e-3), seeds 0-2; all five SG learning rates for `sg_same` (18 runs).
- [ ] Clean evaluation reward and per-sample gradient MSE (x1e-3) with SEM at the five checkpoints after training starts.
- [ ] Identify the SG learning rate used in Table 4; flag that choosing the best one on the same seeds is post hoc.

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
