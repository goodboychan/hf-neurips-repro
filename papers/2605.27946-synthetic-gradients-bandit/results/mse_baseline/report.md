# What the gradient-MSE number measures: the always-zero estimator

Written by `scripts/mse_baseline.py` from `results/mse_baseline/seeds_cpu2_overall.csv` (40 seeds, CPU) and `results/mse_baseline/table4_t4_overall.csv` (Table 4 rerun, T4, 3 seeds); scope `overall` (the five hidden layers). Post-hoc analysis. MSE and the zero estimator are x10^-3 (printed x10^3), mean ± SEM over seeds. Zero estimator = `target_gradient_norm**2`, the MSE of an estimator that always outputs 0. MSE / zero = ratio of the means (above 1: worse than always answering 0); the per-run range is in brackets. Norms: mean per-sample estimator norm and target norm, means over seeds.

## 1. Step 1000, 40 seeds (seeds_cpu2)

| Runs, estimator | MSE | zero estimator | MSE / zero [per run] | estimator norm | target norm | norm ratio | cosine | sign agreement |
|---|---|---|---|---|---|---|---|---|
| backprop runs, backprop estimator | 359.3 ± 11.9 | 0.816 ± 0.106 | 440 [103, 1579] | 0.2702 | 0.0271 | 10.0 | +0.0148 ± 0.0029 | 0.5039 ± 0.0010 |
| sg_same lr 3e-5 runs, sgprop estimator | 18.3 ± 0.5 | 0.594 ± 0.054 | 31 [14, 143] | 0.1278 | 0.0234 | 5.5 | +0.0067 ± 0.0072 | 0.5023 ± 0.0019 |
| sg_same lr 3e-5 runs, backprop estimator | 288.9 ± 10.0 | 0.594 ± 0.054 | 487 [187, 2004] | 0.2379 | 0.0234 | 10.2 | +0.0118 ± 0.0029 | 0.5026 ± 0.0008 |

- Backprop / sgprop MSE (the paper's comparison): 19.6x. Zero estimator / sgprop MSE: 0.032 (zero of the sg_same runs); the zero estimator is 31x below sgprop and 440x below backprop.
- Runs whose MSE is above the zero estimator's: backprop 40 of 40, sgprop 40 of 40. Runs whose mean estimator norm is more than twice the target norm (then MSE > ||t||^2 follows from the logged norms alone: E||g-t||^2 >= (E||g|| - ||t||)^2): backprop 40, sgprop 40.
- How much of the MSE is the size of the estimates: MSE = E||g||^2 - 2 E<g,t> + ||t||^2 and |E<g,t>| <= ||t|| E||g|| (Cauchy-Schwarz per sample), so the logged columns bound the second moment E||g||^2 to MSE - ||t||^2 ± 2 ||t|| E||g|| (x10^3, per run, then the mean over seeds):
  - backprop runs, backprop estimator: E||g||^2 between 343.7 and 373.2
  - sg_same lr 3e-5 runs, sgprop estimator: E||g||^2 between 11.7 and 23.8
  - sg_same lr 3e-5 runs, backprop estimator: E||g||^2 between 277.0 and 299.7

## 2. Steps 200-1000, 40 seeds: MSE / zero estimator

| Runs, estimator | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop runs, backprop estimator | 166.6 / 0.288 = 578 | 262.9 / 0.575 = 457 | 349.1 / 0.773 = 452 | 350.7 / 0.788 = 445 | 359.3 / 0.816 = 440 |
| sg_same lr 3e-5 runs, sgprop estimator | 12.2 / 0.338 = 36 | 14.1 / 0.560 = 25 | 16.2 / 0.629 = 26 | 16.4 / 0.623 = 26 | 18.3 / 0.594 = 31 |
| sg_same lr 3e-5 runs, backprop estimator | 200.0 / 0.338 = 592 | 275.0 / 0.560 = 491 | 291.3 / 0.629 = 463 | 283.3 / 0.623 = 455 | 288.9 / 0.594 = 487 |

Cells: MSE / zero estimator = ratio (x10^-3, means over 40 seeds).

## 3. Scale-free agreement with the target, 40 seeds

Paired by run: inside an sg_same lr 3e-5 run both estimators are evaluated on the same 256 samples and the same target; difference sgprop minus backprop, mean and 95% t-interval over the 40 runs. Paired by seed: sgprop in the sg_same run minus backprop in the backprop run of the same seed (different policies and targets).

| Step | cosine, sgprop | cosine, backprop (same runs) | difference, paired by run | cosine, backprop runs | difference, paired by seed | sign, sgprop | sign, backprop (same runs) | sign difference, paired by run | sign, backprop runs | sign difference, paired by seed |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 | +0.0273 | +0.0388 | -0.0114 [-0.0342, +0.0114] | +0.0375 | -0.0101 [-0.0362, +0.0160] | 0.5075 | 0.5083 | -0.0008 [-0.0073, +0.0057] | 0.5088 | -0.0013 [-0.0096, +0.0071] |
| 400 | +0.0283 | +0.0235 | +0.0048 [-0.0225, +0.0321] | +0.0278 | +0.0004 [-0.0282, +0.0291] | 0.5084 | 0.5047 | +0.0037 [-0.0022, +0.0095] | 0.5042 | +0.0043 [-0.0029, +0.0114] |
| 600 | +0.0216 | +0.0209 | +0.0007 [-0.0232, +0.0245] | +0.0290 | -0.0074 [-0.0331, +0.0183] | 0.5079 | 0.5048 | +0.0031 [-0.0021, +0.0082] | 0.5067 | +0.0012 [-0.0046, +0.0070] |
| 800 | +0.0209 | +0.0171 | +0.0038 [-0.0167, +0.0244] | +0.0225 | -0.0016 [-0.0224, +0.0191] | 0.5063 | 0.5048 | +0.0015 [-0.0036, +0.0066] | 0.5056 | +0.0007 [-0.0041, +0.0056] |
| 1000 | +0.0067 | +0.0118 | -0.0051 [-0.0207, +0.0105] | +0.0148 | -0.0081 [-0.0234, +0.0071] | 0.5023 | 0.5026 | -0.0004 [-0.0043, +0.0035] | 0.5039 | -0.0016 [-0.0058, +0.0026] |

One-sample 95% t-intervals of the mean cosine at step 1000 (above 0: the estimates lean towards the target on average):

- backprop runs, backprop estimator: +0.0148 [+0.0090, +0.0207]
- sg_same lr 3e-5 runs, sgprop estimator: +0.0067 [-0.0079, +0.0214]
- sg_same lr 3e-5 runs, backprop estimator: +0.0118 [+0.0061, +0.0176]

## 4. Other SG learning rates, step 1000, 40 seeds (sg_same runs)

| SG lr | reward | sgprop MSE | zero estimator | MSE / zero | norm ratio | cosine, sgprop | cosine, backprop (same runs) | cosine difference, paired by run | sign, sgprop |
|---|---|---|---|---|---|---|---|---|---|
| 1e-5 | 0.479 | 6.92 | 0.381 | 18 | 3.8 | +0.0354 | +0.0168 | +0.0186 [+0.0022, +0.0350] | 0.5112 |
| 3e-5 | 0.546 | 18.3 | 0.594 | 31 | 5.5 | +0.0067 | +0.0118 | -0.0051 [-0.0207, +0.0105] | 0.5023 |
| 1e-4 | 0.527 | 235.7 | 1.129 | 209 | 14.2 | +0.0029 | +0.0105 | -0.0076 [-0.0266, +0.0114] | 0.5019 |
| 3e-4 | 0.288 | 4327.1 | 0.634 | 6829 | 80.2 | +0.0030 | -0.0203 | +0.0233 [+0.0088, +0.0378] | 0.5013 |
| 1e-3 | 0.134 | 83998.9 | 0.126 | 666736 | 791.4 | -0.0003 | -0.0563 | +0.0561 [+0.0458, +0.0663] | 0.5000 |

## 5. Table 4 rerun (table4_t4, T4, seeds 0-2), step 1000

| Row | MSE | paper MSE | zero estimator | MSE / zero [per run] | norm ratio | cosine | sign agreement |
|---|---|---|---|---|---|---|---|
| backprop | 350.6 ± 47.0 | 380 | 0.951 ± 0.259 | 369 [178, 601] | 9.1 | +0.0084 | 0.5020 |
| sg_same lr 3e-5 (sgprop) | 18.0 ± 1.1 | 21.0 | 0.492 ± 0.069 | 37 [29, 56] | 5.8 | +0.0236 | 0.5046 |
| sg_same lr 1e-5 (sgprop) | 8.21 ± 0.25 |  | 0.228 ± 0.075 | 36 [23, 59] | 5.4 | +0.0763 | 0.5229 |
| sg_fresh5 lr 1e-5 (sgprop-5) | 5.82 ± 0.25 | 6.31 | 0.504 ± 0.134 | 12 [7, 21] | 2.7 | -0.0079 | 0.4988 |
| sg_fresh10 lr 1e-5 (sgprop-10) | 5.42 ± 0.46 | 5.37 | 0.355 ± 0.084 | 15 [12, 23] | 3.1 | +0.0839 | 0.5197 |

The paper does not report the target norm, so the zero estimator's value for the paper's own runs is not known.

## 6. What the logged columns cannot give

- The MSE after the best rescaling, min_c (1/N) sum_i ||c g_i - t||^2 = ||t||^2 - (E<g,t>)^2 / E||g||^2, needs E||g||^2 and E<g,t> over the samples. The runs log the mean norm E||g|| and the mean cosine E[<g,t> / (||g|| ||t||)], not these, so it cannot be computed from the files. With c = 0 allowed, it is at most ||t||^2 (the zero estimator) for every estimator.
- The sign agreement of the zero estimator (torch.sign(0) matches only entries where the target is exactly 0); the share of exact zeros is not logged.
- Per-sample values (spread of the norms, cosine against norm); only means over the 256 samples are logged.
