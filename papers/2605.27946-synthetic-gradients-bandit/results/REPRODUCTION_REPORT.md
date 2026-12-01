# Reproduction report: Table 4 claim, "Is Backpropagation Optimal?" (arXiv 2605.27946)

**Claim under test** (Table 4, Appendix K.1, p. 34): On the MNIST contextual bandit with noisy rewards,
a SparseNet trained with same-batch synthetic-gradient propagation (`sg_same`, fixed theta = 0.5,
same samples and learning rate as backprop) reaches a higher clean evaluation reward than the same
SparseNet trained with backpropagation at every checkpoint (0.474±0.0065 vs 0.363±0.0091 at step 600;
0.602±0.027 vs 0.521±0.02 at step 1000), with ~18x lower per-sample gradient-estimation MSE at
step 1000 (21.0±0.73 vs 380±15, x10^-3).

**Falsification criterion:** the claim fails if, rerun under the same settings, sgprop's evaluation
reward at steps 400-1000 is not higher than backprop's by more than the combined SEMs, or sgprop's
gradient-estimation MSE is not clearly below backprop's.

## Verdict: reward claim FALSIFIED — the gradient-MSE part replicates

We reran the author's own sweep script (`exp-mnist-bandit/ablations/mse/sweep_sg_lr.sh`) unmodified at
pinned commit `fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c` — settings: policy-lr 1e-3, policy-entropy-coef
0.01, gradient-validation-size 256, reward-eval-size 4000, same-batch-sg-steps 2, theta 0.5, 1000 steps,
seeds 0-2, SG learning rates {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}. All 48 runs (4 methods x 3 seeds x [5 SG
LRs, or 1 for backprop]) completed; the author's summarizer, rerun on the complete sweep, excluded 0 runs.

### Panel A — clean evaluation reward (mean ± SEM over 3 seeds)

Paper Table 4 rows interleaved with ours. "sg_same" is the claim's variant; paper's "sgprop-5"/"sgprop-10"
are the fresh-predictor variants (our `sg_fresh5`/`sg_fresh10`, headline LR 1e-5).

| method | step 200 | step 400 | step 600 | step 800 | step 1000 |
|---|---|---|---|---|---|
| backprop — paper | 0.186±0.0043 | 0.252±0.011 | 0.363±0.0091 | 0.438±0.012 | 0.521±0.02 |
| backprop — ours | 0.194±0.005 | **0.377±0.043** | **0.479±0.041** | **0.557±0.024** | **0.603±0.012** |
| sgprop / sg_same — paper | 0.223±0.015 | 0.361±0.0075 | 0.474±0.0065 | 0.532±0.013 | 0.602±0.027 |
| sg_same, lr 1e-5 — ours | 0.238±0.034 | 0.275±0.024 | 0.313±0.040 | 0.425±0.063 | 0.511±0.056 |
| sg_same, lr 3e-5 — ours (headline) | 0.215±0.017 | 0.315±0.017 | 0.384±0.026 | 0.462±0.046 | 0.502±0.046 |
| sgprop-5 — paper | 0.453±0.035 | 0.634±0.017 | 0.730±0.015 | 0.773±0.01 | 0.800±0.018 |
| sg_fresh5, lr 1e-5 — ours | 0.431±0.019 | 0.654±0.006 | 0.733±0.009 | 0.785±0.006 | 0.814±0.005 |
| sgprop-10 — paper | 0.503±0.025 | 0.693±0.012 | 0.753±0.0028 | 0.796±0.0058 | 0.822±0.0062 |
| sg_fresh10, lr 1e-5 — ours | 0.506±0.021 | 0.706±0.008 | 0.774±0.009 | 0.821±0.007 | 0.838±0.008 |

**Reward verdict:** same-batch sgprop is **lower** than backprop at every checkpoint 400-1000 — the
opposite of the claim. For the headline row (lr 3e-5), the sg_same − backprop gap is −0.063 at step 400
(combined SEM 0.060), −0.095 at 600 (0.067), −0.096 at 800 (0.070), −0.101 at 1000 (0.058): not higher
anywhere, and beyond the combined SEMs at steps 600-1000. For lr 1e-5 the gaps are −0.102 (400),
−0.166 (600), −0.132 (800), −0.092 (1000). **No sg_same learning rate beats backprop at any checkpoint
400-1000**, so the conclusion does not depend on the LR selection rule.

### Panel B — per-sample gradient-estimation MSE, x10^-3 (mean ± SEM over 3 seeds)

| method | step 200 | step 400 | step 600 | step 800 | step 1000 |
|---|---|---|---|---|---|
| backprop — paper | 196±9.6 | 222±20 | 290±15 | 335±28 | 380±15 |
| backprop — ours | 167.0±7.8 | 285.3±18.4 | 352.8±31.7 | 424.8±34.5 | 350.6±47.0 |
| sgprop / sg_same — paper | 11.5±1.9 | 13.6±1.5 | 17.2±1.9 | 17.4±0.81 | 21.0±0.73 |
| sg_same, lr 1e-5 — ours | 5.2±0.4 | 6.4±1.0 | 8.4±0.5 | 8.2±0.2 | 8.2±0.2 |
| sg_same, lr 3e-5 — ours (headline) | 22.6±10.8 | 15.1±3.7 | 17.2±2.6 | 16.6±1.8 | 18.0±1.1 |
| sgprop-5 — paper | 6.86±0.46 | 6.30±0.43 | 5.80±0.64 | 6.04±0.45 | 6.31±0.27 |
| sg_fresh5, lr 1e-5 — ours | 5.9±0.3 | 6.6±0.1 | 5.8±0.7 | 5.8±0.6 | 5.8±0.3 |
| sgprop-10 — paper | 6.04±0.061 | 5.15±0.51 | 5.00±0.52 | 4.79±0.31 | 5.37±0.78 |
| sg_fresh10, lr 1e-5 — ours | 5.6±0.4 | 6.0±0.4 | 5.6±0.3 | 4.5±0.5 | 5.4±0.5 |

**MSE verdict:** backprop / sg_same ratio at step 1000 = **19.5x (ours) vs ~18x (paper)** — the
gradient-estimation part of the claim replicates clearly. Same-batch SG predictors do estimate the batch
gradient an order of magnitude more accurately than backprop's per-sample noise floor; that accuracy
gain simply does not translate into the claimed reward advantage for this variant.

### Key observation: where the reproduction matches and where it diverges

With the same script and settings, the two rows that use *fresh* predictors reproduce the paper to
within 0.025 reward at every step (sg_fresh5 vs sgprop-5: |Δ| ≤ 0.022; sg_fresh10 vs sgprop-10:
|Δ| ≤ 0.025; both at LR 1e-5), and their MSEs agree to well under 1.5 x10^-3. The mismatch is specific
to the backprop and same-batch rows: our backprop runs consistently **above** the paper's backprop
(0.377 vs 0.252 at step 400, 0.479 vs 0.363 at 600, 0.603 vs 0.521 at 1000), while our sg_same runs
**below** the paper's sgprop (0.315 vs 0.361 at 400, 0.384 vs 0.474 at 600, 0.502 vs 0.602 at 1000).
Under our rerun the paper's ordering collapses: the paper's sgprop-at-step-1000 level (0.602) is where
our *backprop* lands (0.603). Note this is a 3-seed, 1-sweep comparison — the backprop row carries the
largest seed variance (SEM 0.041-0.046), and we cannot rule out that the paper's backprop row is a
low-side draw; but under the paper's own protocol the claim's direction does not appear.

### SG learning-rate selection (stated explicitly)

The paper does not state which SG learning rate Table 4 uses. The author summarizer's reward-best rule
(final reward at step 1000) picks **1e-5** for sg_same (0.511±0.056). Our headline row uses **3e-5**,
selected by mean reward over steps 400-1000 (the checkpoints the claim covers); 3e-5 also has the MSE
closest to the paper's 21.0 (18.0±1.1). Both rows are shown in the tables above; all five LRs per
variant are in the per-LR appendix (`analysis_reagg_062920/results/analysis/table4_comparison.md`).
Selection on the same three seeds is a post-hoc choice — one that favors the claim, and the claim still
fails under either rule.

### Context: full four-method ranking at step 1000 (ours, headline LR each)

| method | reward | MSE x10^-3 |
|---|---|---|
| sg_fresh10, lr 1e-5 | 0.838±0.008 | 5.4±0.5 |
| sg_fresh5, lr 1e-5 | 0.814±0.005 | 5.8±0.3 |
| backprop | 0.603±0.012 | 350.6±47.0 |
| sg_same, lr 3e-5 | 0.502±0.046 | 18.0±1.1 |

Fresh-predictor SG methods beat backprop decisively — consistent with the paper's broader story and
with the paper's sgprop-5/-10 rows, which we reproduce closely. The claim's specific variant,
same-batch sgprop, ranks *last* in reward despite the lowest-tier MSE.

## Run history (stated honestly)

- **Attempt 1** (sweep root `20261201-015749`): first launch of the sweep; 3 of its runs died on a
  concurrent MNIST-download race (`EOFError` on a truncated gz). Canceled; its results were discarded
  and are not part of the reported data. **Its logs were lost with the sandbox and are not in the
  dataset.**
- **Attempt 2**: a fresh sandbox for a full rerun; the sandbox stopped at its 6300 s idle timeout
  mid-sweep. **No results and no logs survived; they are not in the dataset.**
- **Attempt 3 = the reported sweep** (root `20261201-062920`): one unmodified `sweep_sg_lr.sh` run of
  all 48 runs with `MAX_RUNS=8`, MNIST pre-downloaded into the repo `data/` dir by the setup step
  beforehand (the race fix). 48/48 runs completed; every run has evaluations at steps 1, 200, 400, 600,
  800, 1000 and ends with "saved results". All run logs and evaluations for this sweep are in the
  dataset under `ablations/mse/results/20261201-062920_mse_sweep/`.
- **A canceled `sgprop-missing` sandbox** launched to rerun 6 runs that turned out to already be
  complete — it changed no run files and produced no data.
- Caveat kept for transparency: `.../20261201-062920_mse_sweep/analysis/excluded_runs.csv` flags the
  last 6 runs only because an aggregation was executed while the sweep was still running; the final
  re-aggregation (`ablations/mse/analysis_reagg_062920/`, 0 runs excluded) supersedes it. No run files
  were ever modified after completion.

## Deviations from the paper / author setup

1. **Hardware**: the authors' compute is not stated; runs executed on a single t4-small GPU (the
   author's sweep script passes `--device auto`; the network is 5 layers x width 200).
2. **Dependencies**: the author `requirements.txt` is unpinned; we pinned torch 2.5.1+cu121,
   torchvision 0.20.1+cu121, numpy 2.5.4, pandas 3.1.2, matplotlib 3.11.2, tqdm 4.70.1,
   certifi 2026.11.20, huggingface_hub 2.5.0 (exact freeze of the run environment in
   `push_extra/environment.txt`).
3. **Parallelism**: `MAX_RUNS=8` concurrent runs vs the sweep script's default of 1 — throughput only;
   each run's process, seed, order-in-principle and hyperparameters are unchanged.
4. **MNIST pre-download**: performed by our `setup.sh` before the sweep (a wrapper step outside the
   author script, added after the attempt-1 race; the sweep script itself is unmodified).
5. **Aggregation**: the per-checkpoint tables and claim-check arithmetic are ours
   (`aggregate.py`); their metric semantics — eval_reward at checkpoint steps, MSE =
   `mean_squared_l2_error` at scope `overall` summed over the 5 hidden layers, estimator `backprop`
   rows for backprop and `sgprop` rows for SG variants, SEM (ddof=1) over seeds — are copied from the
   author's `summarize_sweep.py`, whose own outputs are also included.

## Environment and provenance

- Paper: https://arxiv.org/abs/2605.27946 (Section 6, Appendix I.3, K.1; Table 4, p. 34)
- Author code: github.com/jackyzyb/sgprop @ `fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c`
- 48/48 runs x 1000 steps, 6 evaluations each (step 1 pre-training + the five checkpoints);
  clean-eval reward on 4000 held-out clean labels; gradient MSE on 256 validation samples, summed over
  the hidden layers (scope `overall`), reported x10^-3; ± is the SEM (ddof=1) over the 3 seeds.
- Runs + full logs: `ablations/mse/results/20261201-062920_mse_sweep/` in this dataset.
- Analysis: `ablations/mse/analysis_reagg_062920/` (author summarizer outputs, our Table-4 comparison,
  per-run long CSV, per-LR appendix, analysis pip freeze).
- Scripts as they ran: `push_extra/` (`run_all.sh`, `setup.sh` equivalent steps, `pusher.py`,
  `aggregate.py`, `environment.txt`, `sweep_full.log`).
