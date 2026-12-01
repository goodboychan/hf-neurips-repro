# Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency

- arXiv: https://arxiv.org/abs/2605.27946v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.27946
- Authors: Yibo Jacky Zhang, Zeyu Tang, Sanmi Koyejo
- Status: **done — falsified** (reward part; the gradient-MSE part replicates) (agent: ML Intern)
- Compute: one Hugging Face t4-small GPU sandbox; the full 48-run sweep took 1 h 51 min with 8 runs in parallel (authors give no runtime)
- Submission Space: https://huggingface.co/spaces/chans/neurips26-repro-2605.27946
- Results dataset (per-run evaluations and logs, author summarizer outputs): https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro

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

- [x] Use the MSE ablation (`exp-mnist-bandit/ablations/mse/`), which produces Table 4, with the settings of its sweep script (they differ from `train.py` defaults).
- [x] backprop and `sg_same` (fixed lambda 0.5, policy lr 1e-3), seeds 0-2, all five SG learning rates. The run
  covered the full author sweep instead (48 runs: also `sg_fresh5` and `sg_fresh10`), so all four rows of Table 4
  could be compared.
- [x] Clean evaluation reward and per-sample gradient MSE (x1e-3) with SEM at the five checkpoints after training starts.
- [x] SG learning rate of Table 4: the paper does not state it. Both candidate rules are reported (see Results);
  choosing on the same three seeds is post hoc and favours the claim.

## Deviations from the paper

- Hardware: one NVIDIA T4 (Hugging Face t4-small); the authors do not state theirs. The author sweep script
  `ablations/mse/sweep_sg_lr.sh` ran unmodified at the pinned commit with `MAX_RUNS=8` parallel runs (script
  default 1); this changes throughput only.
- Environment: the author `requirements.txt` is unpinned; pinned versions are in
  [`env/requirements.txt`](env/requirements.txt) (torch 2.5.1+cu121) and the full freeze in
  [`results/environment.txt`](results/environment.txt).
- MNIST is downloaded once by [`setup.sh`](setup.sh) before the sweep, because parallel downloads raced in the
  first attempt. This is a wrapper step outside the author code.
- The per-checkpoint tables come from our [`aggregate.py`](aggregate.py), which uses the author
  `summarize_sweep.py` definitions: MSE is `mean_squared_l2_error` summed over the five hidden layers (action
  layer excluded), the `backprop` estimator rows for backprop and the `sgprop` rows for the SG variants; SEM
  with ddof = 1 over 3 seeds. The author summarizer's own outputs are in `results/author_summarizer_*`.
- Run history: attempt 1 (3 runs died on the MNIST download race, canceled) and attempt 2 (the sandbox stopped
  at its idle timeout mid-sweep, no results) left no logs; they were lost with their sandboxes. Attempt 3 is
  the reported sweep (48/48 runs, exit 0). A later sandbox started to rerun 6 runs that were already complete
  was canceled before it changed anything. Details in [`logs/DRIVER_LOG_NOTE.md`](logs/DRIVER_LOG_NOTE.md).

## Results

Mean ± SEM over seeds 0–2. Paper rows are Table 4; "sgprop" in the paper is our `sg_same`, "sgprop-5/-10"
are `sg_fresh5/10`. The headline `sg_same` row uses SG lr 3e-5 (best mean reward over steps 400–1000; its MSE
is also closest to the paper's); the author summarizer's rule (best final reward) picks 1e-5. All five SG
learning rates per method are in [`results/table4_comparison.md`](results/table4_comparison.md).

Clean evaluation reward:

| Method | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop, paper | 0.186 ± 0.0043 | 0.252 ± 0.011 | 0.363 ± 0.0091 | 0.438 ± 0.012 | 0.521 ± 0.02 |
| backprop, ours | 0.194 ± 0.005 | 0.377 ± 0.043 | 0.479 ± 0.041 | 0.557 ± 0.024 | 0.603 ± 0.012 |
| sgprop, paper | 0.223 ± 0.015 | 0.361 ± 0.0075 | 0.474 ± 0.0065 | 0.532 ± 0.013 | 0.602 ± 0.027 |
| sg_same lr 3e-5, ours | 0.215 ± 0.017 | 0.315 ± 0.017 | 0.384 ± 0.026 | 0.462 ± 0.046 | 0.502 ± 0.046 |
| sg_same lr 1e-5, ours | 0.238 ± 0.034 | 0.275 ± 0.024 | 0.313 ± 0.040 | 0.425 ± 0.063 | 0.511 ± 0.056 |
| sgprop-5, paper | 0.453 ± 0.035 | 0.634 ± 0.017 | 0.730 ± 0.015 | 0.773 ± 0.01 | 0.800 ± 0.018 |
| sg_fresh5 lr 1e-5, ours | 0.431 ± 0.019 | 0.654 ± 0.006 | 0.733 ± 0.009 | 0.785 ± 0.006 | 0.814 ± 0.005 |
| sgprop-10, paper | 0.503 ± 0.025 | 0.693 ± 0.012 | 0.753 ± 0.0028 | 0.796 ± 0.0058 | 0.822 ± 0.0062 |
| sg_fresh10 lr 1e-5, ours | 0.506 ± 0.021 | 0.706 ± 0.008 | 0.774 ± 0.009 | 0.821 ± 0.007 | 0.838 ± 0.008 |

Per-sample gradient-estimation MSE (x10^-3):

| Method | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop, paper | 196 ± 9.6 | 222 ± 20 | 290 ± 15 | 335 ± 28 | 380 ± 15 |
| backprop, ours | 167.0 ± 7.8 | 285.3 ± 18.4 | 352.8 ± 31.7 | 424.8 ± 34.5 | 350.6 ± 47.0 |
| sgprop, paper | 11.5 ± 1.9 | 13.6 ± 1.5 | 17.2 ± 1.9 | 17.4 ± 0.81 | 21.0 ± 0.73 |
| sg_same lr 3e-5, ours | 22.6 ± 10.8 | 15.1 ± 3.7 | 17.2 ± 2.6 | 16.6 ± 1.8 | 18.0 ± 1.1 |
| sg_same lr 1e-5, ours | 5.2 ± 0.4 | 6.4 ± 1.0 | 8.4 ± 0.5 | 8.2 ± 0.2 | 8.2 ± 0.2 |
| sgprop-5, paper | 6.86 ± 0.46 | 6.30 ± 0.43 | 5.80 ± 0.64 | 6.04 ± 0.45 | 6.31 ± 0.27 |
| sg_fresh5 lr 1e-5, ours | 5.9 ± 0.3 | 6.6 ± 0.1 | 5.8 ± 0.7 | 5.8 ± 0.6 | 5.8 ± 0.3 |
| sgprop-10, paper | 6.04 ± 0.061 | 5.15 ± 0.51 | 5.00 ± 0.52 | 4.79 ± 0.31 | 5.37 ± 0.78 |
| sg_fresh10 lr 1e-5, ours | 5.6 ± 0.4 | 6.0 ± 0.4 | 5.6 ± 0.3 | 4.5 ± 0.5 | 5.4 ± 0.5 |

- Reward: `sg_same` is below backprop at every checkpoint from step 400 to 1000, for all five SG learning rates.
  For the headline row the gap is -0.063 at step 400 (sum of SEMs 0.060), -0.095 at 600 (0.067), -0.096 at 800
  (0.070) and -0.101 at 1000 (0.058). For lr 1e-5 it is -0.102, -0.166, -0.132 and -0.092.
- MSE: `sg_same` estimates the gradient about 19.5x more accurately than backprop at step 1000 (paper: about
  18x).
- The two fresh-predictor rows match the paper to within 0.025 reward at every step, under the same script and
  settings. The mismatch is in the backprop row (ours is higher: 0.479 vs 0.363 at step 600) and the
  same-batch row (ours is lower: 0.384 vs 0.474 at step 600).
- The tables were recomputed from the per-run `evaluations.csv` files in the results dataset, independently of
  the agent's `aggregate.py`. All values match, except one last-digit rounding difference (sg_fresh5 lr 1e-3, step 1000 MSE: 36946.0 vs 36946.1).

## Verdict

**Falsified** (the reward part). With the authors' own Table 4 sweep script at the pinned commit, same-batch
sgprop does not reach a higher clean evaluation reward than backprop: it is lower at every checkpoint from step
400 to 1000 for every SG learning rate, by more than the summed SEMs at steps 600–1000. The gradient-MSE part
replicates (about 19.5x lower). The same run reproduces the paper's sgprop-5 and sgprop-10 rows closely, so the
problem is specific to the backprop and same-batch rows. We could not find a setting in the paper that explains
it; the SG learning rate behind Table 4 is not stated.

## Artifacts

- Run script: [`setup.sh`](setup.sh) then [`run_all.sh`](run_all.sh) (clones the author code at the pinned commit,
  installs the pinned environment, runs the 48-run sweep, the author summarizer and [`aggregate.py`](aggregate.py);
  [`pusher.py`](pusher.py) uploads results to the Hub while the sweep runs). Needs one CUDA GPU.
- Environment: [`env/requirements.txt`](env/requirements.txt); full freeze in
  [`results/environment.txt`](results/environment.txt); [`results/torch_versions.txt`](results/torch_versions.txt),
  [`results/nvidia_smi.txt`](results/nvidia_smi.txt)
- Results: [`results/`](results/) (report, Table 4 comparison with all SG learning rates, per-run long CSV,
  author summarizer outputs)
- Logs: [`logs/sweep_full.log`](logs/sweep_full.log) (driver log), [`logs/DRIVER_LOG_NOTE.md`](logs/DRIVER_LOG_NOTE.md)
  (run history). The 48 per-run logs (about 10 MB) stay on the Hub; [`logs/RUN_LOGS.md`](logs/RUN_LOGS.md) lists
  them with links and SHA-256 hashes.
- Agent trace: [chans/neurips26-repro-traces · d031a62d.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/d031a62d.jsonl) (full ML Intern session, tool calls included)
- HF Space: https://huggingface.co/spaces/chans/neurips26-repro-2605.27946
