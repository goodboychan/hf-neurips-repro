---
title: "Repro: sgprop MNIST-bandit Table 4 (arXiv 2605.27946)"
sdk: static
---

# Reproduction of the Table 4 claim — *Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency*

**Claim under test (quoted from the claim card):**

> "On the MNIST contextual bandit with noisy rewards, a SparseNet trained with synthetic gradient propagation (fixed λ = 0.5, same samples and learning rate as backprop) reaches a higher clean evaluation reward than the same SparseNet trained with backpropagation at every checkpoint: 0.474 ± 0.0065 vs. 0.363 ± 0.0091 at step 600 and 0.602 ± 0.027 vs. 0.521 ± 0.02 at step 1000. Its per-sample gradient-estimation MSE is about 18x lower at step 1000 (21.0 ± 0.73 vs. 380 ± 15, ×10^-3)."

## Update (Modal rerun and 40 seeds, Claude Code): **still FALSIFIED (reward part); the gradient-MSE part replicates**

- The authors' Table 4 sweep, rerun on Modal T4 (48 runs, one container per run), is byte-identical to the
  sweep below: all 48 `evaluations.csv` files match.
- 40 seeds (backprop and same-batch sgprop at five SG learning rates, 240 runs on Modal CPU). In a test fixed
  before the runs (SG lr chosen on seeds 0-9 by the author summarizer's rule, giving 3e-5; gap on seeds 10-39),
  the 95% upper bounds of sgprop's advantage at steps 400-1000 (+0.059, +0.037, +0.047, +0.035) are all below
  the paper's gaps (+0.109, +0.111, +0.094, +0.081). sgprop has a small early advantage (about +0.03 at steps
  200-400) and is level with backprop from step 600.
- None of the 9,880 three-seed subsets of the 40 seeds gives the paper's gap at every step 400-1000, and the
  paper's error bars are 1.2-4.6 times smaller than the median three-seed SEM of this code.
- MSE at SG lr 3e-5 over 40 seeds: 19.6 times lower than backprop at step 1000 (paper: about 18 times).
- Run it: `bash falsify.sh` (20 Modal CPU runs, about 8.5 min, about $0.13), or the full reproduction with
  `modal run modal_app.py::table4`, `::seeds` and `::aggregate`. All Modal work cost $5.34.
- Details: [README_repo.md](README_repo.md) (section *Modal rerun and 40 seeds*), [results/modal/](results/modal/),
  [logs/modal/](logs/modal/); per-run directories in the dataset under `modal/`.

The sections below are the earlier ML Intern write-up, unchanged.

## Verdict: **FALSIFIED (reward part) — the gradient-MSE part replicates**

We reran the author's own sweep script unmodified — all 48 runs (backprop, same-batch sgprop, and the
two fresh-predictor variants × 3 seeds × {5 SG learning rates, or 1 for backprop}), the author's
settings (policy-lr 1e-3, entropy-coef 0.01, gradient-validation 256, reward-eval 4000,
same-batch-sg-steps 2, fixed θ = 0.5, 1000 steps), pinned commit `fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c`.
The author's summarizer on the complete sweep excludes 0 runs.

**Reward (primary evidence: 6 pooled seeds** at the sweep's settings, entropy 0.01 — seeds 0–2 from the
Table-4 sweep, 3–5 from the follow-up diagnostics**):** no reward advantage of same-batch sgprop over
backprop is detected at any checkpoint 400–1000 — sgprop is never higher than backprop by more than the
combined SEMs, the claim's own falsification rule. The sg_same − backprop gap over 6 seeds is +0.035,
+0.011, −0.026, −0.048 (lr 3e-5) and −0.011, −0.034, −0.030, −0.050 (lr 1e-5) at steps 400–1000 — within
noise everywhere. The paper's gaps (+0.109, +0.111, +0.094, +0.081) lie 1.5–2.7 standard errors of the
difference from our 6-seed estimate (paired per-seed gaps). In the 3-seed Table-4 sweep (same protocol)
sgprop was lower than backprop at every checkpoint 400–1000, beyond the combined SEMs at 600–1000.

**Gradient MSE (primary evidence: 6 pooled seeds, step 1000): backprop/sg_same = 44× (lr 1e-5) /
18.6× (lr 3e-5)**, against the paper's ~18× (21.0 vs 380 ×10⁻³) — the mechanism claim replicates clearly
(3-seed sweep: 19.5×).

**Key observation:** with the same script and settings, the fresh-predictor rows reproduce the paper to
within 0.025 reward at every step (sg_fresh5 vs paper's sgprop-5 |Δ| ≤ 0.022; sg_fresh10 vs sgprop-10
|Δ| ≤ 0.025). For the backprop row, the first 3 seeds ran high by chance: seeds 3–5 alone give backprop
0.247, 0.329, 0.444, 0.540 at steps 400–1000, matching the paper's 0.252, 0.363, 0.438, 0.521. Over the
6 pooled seeds, backprop and sg_same are statistically indistinguishable (gaps within noise at
400–1000), so the paper's separation of these two rows (+0.08 to +0.11) does not appear.

The code's seed-to-seed spread is much larger than the paper's error bars: at step 600 the backprop SD
over 6 seeds is 0.098 (3-seed SEM ≈ 0.056) and sg_same's 0.052–0.086 (3-seed SEM ≈ 0.030–0.050), versus
the paper's 0.0091 and 0.0065. With that variance, 3 seeds cannot establish a gap of about 0.1 — and 6
seeds show none. We state this as an observation and do not speculate about the cause.

## Reward evidence (mean ± SEM over seeds)

**Primary: 6 pooled seeds** (entropy 0.01, sweep settings; seeds 0–2 from the Table-4 sweep, 3–5 from
the diagnostics):

| method | step 200 | step 400 | step 600 | step 800 | step 1000 |
|---|---|---|---|---|---|
| backprop — ours, 6 seeds | 0.184±0.014 | 0.312±0.037 | 0.404±0.040 | 0.500±0.031 | 0.571±0.025 |
| backprop — paper | 0.186±0.0043 | 0.252±0.011 | 0.363±0.0091 | 0.438±0.012 | 0.521±0.02 |
| sg_same, lr 1e-5 — ours, 6 seeds | 0.216±0.022 | 0.302±0.033 | 0.370±0.035 | 0.470±0.036 | 0.522±0.028 |
| sgprop — paper | 0.223±0.015 | 0.361±0.0075 | 0.474±0.0065 | 0.532±0.013 | 0.602±0.027 |
| sg_same, lr 3e-5 — ours, 6 seeds | 0.206±0.009 | 0.347±0.018 | 0.415±0.021 | 0.475±0.027 | 0.523±0.031 |

**3-seed sweep — same protocol as Table 4** (seeds 0–2, one sweep; "sg_same" is the claim's variant;
the paper's "sgprop-5"/"sgprop-10" are the fresh-predictor variants):

| method | step 200 | step 400 | step 600 | step 800 | step 1000 |
|---|---|---|---|---|---|
| backprop — paper | 0.186±0.0043 | 0.252±0.011 | 0.363±0.0091 | 0.438±0.012 | 0.521±0.02 |
| backprop — ours | 0.194±0.005 | 0.377±0.043 | 0.479±0.041 | 0.557±0.024 | 0.603±0.012 |
| sgprop / sg_same — paper | 0.223±0.015 | 0.361±0.0075 | 0.474±0.0065 | 0.532±0.013 | 0.602±0.027 |
| sg_same, lr 1e-5 — ours | 0.238±0.034 | 0.275±0.024 | 0.313±0.040 | 0.425±0.063 | 0.511±0.056 |
| sg_same, lr 3e-5 — ours (headline) | 0.215±0.017 | 0.315±0.017 | 0.384±0.026 | 0.462±0.046 | 0.502±0.046 |
| sgprop-5 — paper | 0.453±0.035 | 0.634±0.017 | 0.730±0.015 | 0.773±0.01 | 0.800±0.018 |
| sg_fresh5, lr 1e-5 — ours | 0.431±0.019 | 0.654±0.006 | 0.733±0.009 | 0.785±0.006 | 0.814±0.005 |
| sgprop-10 — paper | 0.503±0.025 | 0.693±0.012 | 0.753±0.0028 | 0.796±0.0058 | 0.822±0.0062 |
| sg_fresh10, lr 1e-5 — ours | 0.506±0.021 | 0.706±0.008 | 0.774±0.009 | 0.821±0.007 | 0.838±0.008 |

## Per-sample gradient-estimation MSE, ×10⁻³ (mean ± SEM over 3 seeds)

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

The paper does not state which SG learning rate Table 4 uses; all five LRs per variant are in the
per-LR appendix (`results/table4_comparison.md`), the summarizer's reward-best (final reward) is 1e-5
for sg_same (0.511±0.056 at step 1000), and our headline 3e-5 is the mean-over-steps-400–1000 winner
whose MSE (18.0) is closest to the paper's 21.0. Selecting on the same three seeds is a post-hoc choice
that favors the claim — and the claim still fails under either rule. All 48 runs completed
(0 excluded); full per-run logs are in the dataset.

## How to run

`bash setup.sh && bash run_all.sh` — clones the author code at the pinned commit, installs the pinned
environment (`requirements.txt`; torch cu121 wheels need
`--index-url https://download.pytorch.org/whl/cu121`), pre-downloads MNIST into the repo `data/` dir
(the attempt-1 race fix), then runs the author's full 48-run sweep, the author summarizer, our
per-checkpoint aggregation (`aggregate.py`) and an incremental results pusher (`pusher.py`; set
`PUSH_REPO` and `HF_TOKEN`). The sweep script's own default is `MAX_RUNS=1`; we exported 8. Needs one
CUDA GPU (t4-class or better). Measured wall time for all 48 runs: **1 h 51 min** with `MAX_RUNS=8` on
a t4-small; with the default of 1 the same sweep is a sequential ≈15 h by the same arithmetic.

## Deviations from the authors' setup

- Hardware: single t4-small GPU; the authors' compute is not stated (the author sweep script passes
  `--device auto`; the network is 5 layers × width 200).
- Author `requirements.txt` is unpinned; we pinned the exact environment recorded in
  `results/environment.txt` (torch 2.5.1+cu121, torchvision 0.20.1+cu121, numpy 2.5.4, pandas 3.1.2,
  matplotlib 3.11.2, huggingface_hub 2.5.0).
- `MAX_RUNS=8` vs the script default of 1 — throughput only; run contents, seeds and hyperparameters
  unchanged. `sweep_sg_lr.sh` itself is unmodified at the pinned commit.
- MNIST pre-download is our wrapper step (`setup.sh`), added after attempt 1's download race; it is
  outside the author script.
- Per-checkpoint tables and claim-check arithmetic are ours (`aggregate.py`), with metric semantics
  copied from the author's `summarize_sweep.py` (eval_reward at checkpoint steps; MSE =
  `mean_squared_l2_error` at scope `overall` over the 5 hidden layers; estimator `backprop` rows for
  backprop and `sgprop` rows for SG variants; SEM ddof=1 over seeds).
- Attempt history (see [`logs/DRIVER_LOG_NOTE.md`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/logs/DRIVER_LOG_NOTE.md)):
  attempt 1 hit an MNIST download race in 3 runs and was canceled; attempt 2 was lost to a sandbox idle
  timeout mid-sweep with no results; **the logs of attempts 1–2 were lost with their sandboxes and are
  not in the dataset**. Attempt 3 is the reported sweep, 48/48 runs, exit 0
  ([`logs/sweep_full.log`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/logs/sweep_full.log)).

## Follow-up diagnostics (entropy coefficient and extra seeds)

The sweep sets `--policy-entropy-coef 0.01` while train.py defaults to 0.0 (the paper does not state the
coefficient), and our backprop row ran above the paper's — so we ran **21 further runs** with train.py
directly, exactly the sweep's other arguments (gradient-validation-size 256, reward-eval-size 4000,
policy-lr 1e-3, same-batch-sg-steps 2, fixed θ = 0.5, 1000 steps), into a new results folder
(`results/diag_20261201-090908/` in the dataset); 21/21 completed, 0 failed; the 062920 sweep was not
touched (used read-only for pooling). Full tables: [`results/diag_report.md`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/results/diag_report.md).

- **A — entropy 0.0, seeds 0–2 (12 runs):** backprop drops to 0.289±0.114 at step 1000 (vs 0.603±0.012
  with entropy 0.01; paper 0.521) — **entropy is not the explanation**; removing it moves backprop
  further from the paper. sg_same 3e-5: 0.424±0.042, MSE 15.9±2.7 (paper 21.0). sg_same at 5e-3
  (train.py's default, the paper's Table 1 lr) **diverges catastrophically**: chance-level reward
  (~0.12) and MSE ~10⁶ ×10⁻³.
- **B — entropy 0.01, seeds 3–5 (9 runs), pooled 6 seeds (0–5):** backprop 0.571±0.025 at step 1000 —
  still above the paper's 0.521 but the gap narrows to ≈1 combined SEM; seeds 3–5 alone match the paper's
  backprop row, and our seeds 0–2 ran high. sg_same 0.522±0.028 (1e-5) / 0.523±0.031 (3e-5); pooled
  gaps sg_same − backprop at 400–1000 are negative or within noise — **never above backprop by more
  than the combined SEMs**. Pooled MSE ratio 44× (1e-5) / 18.6× (3e-5) — the MSE part replicates.
- **Verdict impact: none.** The FALSIFIED reward verdict stands; the gradient-MSE part replicates.

## Links

- Paper: [arXiv:2605.27946](https://arxiv.org/abs/2605.27946) (Section 6, Appendix I.3 and K.1; Table 4, p. 34)
- Author code pinned at `fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c`:
  [github.com/jackyzyb/sgprop](https://github.com/jackyzyb/sgprop)
- Full artifacts (per-run evaluations, author summarizer outputs, per-LR appendix, pip freeze,
  failed-attempt disclosures): [chans/sgprop-mnist-bandit-repro](https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro)
  — the 48 per-run `run.log` files are mirrored under [`logs/`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/tree/main/logs) in this Space.
- Agent traces (Hub dataset `chans/neurips26-repro-traces`, tool calls included):
  [d031a62d.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/d031a62d.jsonl) (ML Intern: Table 4 sweep and follow-up) ·
  [881662ec.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/881662ec.jsonl) (Claude Code: Modal rerun and 40 seeds; home path, username and email
  replaced, account metadata removed)
- In this Space: [`run_all.sh`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/run_all.sh) ·
  [`setup.sh`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/setup.sh) ·
  [`aggregate.py`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/aggregate.py) ·
  [`pusher.py`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/blob/main/pusher.py) ·
  [`results/`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/tree/main/results) ·
  [`logs/`](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946/tree/main/logs)
- Our other reproduction in this hackathon (a different paper, arXiv 2605.05755):
  [Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755)

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:0 0 2em"><a href="https://hf.co/chat?mode=ml-intern"><img src="https://hf.co/datasets/huggingface/badges/resolve/main/built-with-ml-intern-lg.svg" alt="Built with ML Intern" style="margin:0"></a><a href="https://hf.co/chat?mode=ml-intern&prompt=Re-run%20the%20Table-4%20sgprop%20reproduction%20with%20more%20seeds" style="display:inline-flex;align-items:center;gap:5px;padding:4px 12px;border:1.5px solid #eee;border-radius:16px;background:#f9fbfc;color:#c2410c;font-weight:600;font-size:14px;text-decoration:none">Re-run with more seeds ›</a></div>
