Reproduce or falsify this claim from the NeurIPS 2026 paper "Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency" (https://arxiv.org/abs/2605.27946).

Claim (Table 4, Appendix K.1, page 34): On the MNIST contextual bandit with noisy rewards, a SparseNet trained with synthetic gradient propagation (fixed λ = 0.5, same samples and learning rate as backprop) reaches a higher clean evaluation reward than the same SparseNet trained with backpropagation at every checkpoint: 0.474 ± 0.0065 vs. 0.363 ± 0.0091 at step 600 and 0.602 ± 0.027 vs. 0.521 ± 0.02 at step 1000. Its per-sample gradient-estimation MSE is about 18x lower at step 1000 (21.0 ± 0.73 vs. 380 ± 15, ×10^-3).

Task: Compare fixed-lambda same-batch sgprop to backprop over three MNIST bandit seeds, report five checkpoints of clean reward and per-sample gradient MSE with SEM and correct 1e-3 units.

Metric: Evaluation reward on clean labels (higher is better) and per-sample gradient-estimation MSE ×10^-3 (lower is better); ± is the standard error of the mean over 3 seeds
Compared against: SparseNet sgprop (λ = 0.5, synthetic-gradient predictors trained on the same batch as the policy) vs. SparseNet backprop, same architecture, learning rate 1e-3, 1000 steps
The claim is falsified if: When rerun under the same settings, sgprop's evaluation reward at steps 400-1000 is not higher than backprop's by more than the combined SEMs, or sgprop's gradient-estimation MSE is not clearly below backprop's.
Author code: https://github.com/jackyzyb/sgprop (pinned at commit fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c)
Compute the authors report: not stated. The network is small (5 layers of width 200), so CPU or a small GPU should do; measure it.

Notes from reading the author code (please verify them yourself):
- Table 4 comes from the MSE ablation in exp-mnist-bandit/ablations/mse/ (see exp-mnist-bandit/ablations/ablations.md), not from the main sweeps (run_sweeps.sh). The claim's "sgprop" is the `sg_same` variant; the baseline is `backprop`.
- Use the settings of ablations/mse/sweep_sg_lr.sh, not train.py's defaults. They differ: the sweep passes --policy-entropy-coef 0.01 (train.py default 0.0), --gradient-validation-size 256 (default 300), --reward-eval-size 4000 (default 1000), --policy-lr 0.001, --same-batch-sg-steps 2 and fixed theta 0.5.
- The sweep runs seeds 0-2 and five SG learning rates (1e-5, 3e-5, 1e-4, 3e-4, 1e-3) per SG method; summarize_sweep.py picks a reward-best and a squared-L2-best SG learning rate. Find in the paper which SG learning rate Table 4 uses, report all five for sg_same, and flag that picking the best one on the same three seeds is a post-hoc choice.
- The smallest run that tests the claim is backprop plus sg_same: 3 + 15 = 18 runs. The sweep script also launches sg_fresh5 and sg_fresh10 (48 runs in total); those are only needed for the full four-method ranking in Table 4.
- Evaluations happen at six evenly spaced points starting before the first policy update; the "five checkpoints" are the ones after training starts.
- Check the 10^-3 units against the summarizer output before comparing with 21.0 and 380.
- requirements.txt is unpinned: record the exact versions you used (pip freeze).

Please:
1. Read the paper (Section 6, Appendix I.3 and K.1) and the author code at the pinned commit.
2. Plan the smallest experiment that tests this exact claim and estimate its cost before running anything: first time one short run, then pick a Hugging Face Jobs flavor (CPU first; a small GPU only if CPU is too slow) and run the runs in parallel with a timeout.
3. Run it, keeping the setup as close to the paper as you can and noting every deviation. If you run at reduced scale, say what that can and cannot establish.
4. Report a table with clean evaluation reward and gradient MSE (×10^-3) with SEM over 3 seeds at each of the five checkpoints, for backprop and for sg_same at the paper's SG learning rate (and the other SG learning rates in a second table), next to the paper's Table 4 values. Then give the verdict (verified, falsified or inconclusive) with a short reason.
5. Put everything in a public Space for the hackathon submission: one script that runs the experiment end to end, the exact environment, the results, the full logs of every run (failed runs too) and the verdict. Ask me before creating the Space.
