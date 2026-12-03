# Open lead: sg_same at policy lr 3e-3 against backprop at 1e-3

- sg_same rows: sweep seeds_cpu2_plr3e-3, 40 seeds x 5 SG lrs (200 runs; missing or incomplete: 0)
- backprop rows: committed run B (results/modal/seeds_cpu2/analysis/runs_long.csv), policy lr 1e-3, 40 seeds
- SG lr chosen on seeds 0-9 (mean sg_same reward at step 1000): **3e-4**; full analysis in `report.md`

## Decision (fixed before the runs)

| step | gap (held-out seeds) | 95% t-interval | paper gap | paper gap inside | lower bound > 0 |
|---|---|---|---|---|---|
| 400 | -0.064 | [-0.087, -0.042] | +0.109 | no | no |
| 600 | -0.065 | [-0.091, -0.038] | +0.111 | no | no |
| 800 | -0.033 | [-0.063, -0.002] | +0.094 | no | no |
| 1000 | -0.021 | [-0.049, +0.007] | +0.081 | no | no |

**Outcome: excluded**: the paper's gap is above the upper 95% bound at every step 400-1000: policy lr 3e-3 does not explain the paper's numbers.

## Secondary checks (descriptive, not part of the decision)

sg_same row at SG lr 3e-4, held-out seeds (n = 30), next to the paper's sgprop row:

| step | ours, mean | 95% t-interval | paper sgprop | paper inside |
|---|---|---|---|---|
| 200 | 0.132 | [0.128, 0.136] | 0.223 | no |
| 400 | 0.244 | [0.230, 0.258] | 0.361 | no |
| 600 | 0.360 | [0.343, 0.377] | 0.474 | no |
| 800 | 0.461 | [0.443, 0.479] | 0.532 | no |
| 1000 | 0.526 | [0.512, 0.539] | 0.602 | no |

3-seed subsets of seeds 0-39 (9,880): gap at least the paper's at every step 400-1000 in 0.00% (SG lr 3e-4) and 0.01% (SG lr picked per subset); the claim's own check (ahead by more than the combined SEMs at every step 400-1000) in 0.0% and 0.3%.

All seeds, every SG lr (paired gap sg_same at policy lr 3e-3 minus backprop at 1e-3, mean and 95% t-interval; from `gaps_all_seeds.csv`):

| SG lr | step 200 | step 400 | step 600 | step 800 | step 1000 |
|---|---|---|---|---|---|
| 1e-5 | -0.046 [-0.069, -0.023] | -0.164 [-0.192, -0.136] | -0.282 [-0.308, -0.256] | -0.362 [-0.386, -0.338] | -0.418 [-0.443, -0.393] |
| 3e-5 | -0.003 [-0.030, +0.023] | -0.110 [-0.138, -0.082] | -0.205 [-0.243, -0.168] | -0.272 [-0.309, -0.235] | -0.324 [-0.371, -0.277] |
| 1e-4 | +0.042 [+0.019, +0.065] | +0.017 [-0.013, +0.047] | -0.033 [-0.067, +0.002] | -0.065 [-0.109, -0.021] | -0.083 [-0.126, -0.040] |
| 3e-4 | -0.051 [-0.064, -0.038] | -0.063 [-0.080, -0.045] | -0.063 [-0.085, -0.042] | -0.038 [-0.063, -0.013] | -0.024 [-0.046, -0.001] |
| 1e-3 | -0.069 [-0.082, -0.056] | -0.163 [-0.180, -0.146] | -0.233 [-0.250, -0.216] | -0.247 [-0.267, -0.226] | -0.244 [-0.266, -0.221] |
| paper | +0.037 | +0.109 | +0.111 | +0.094 | +0.081 |
