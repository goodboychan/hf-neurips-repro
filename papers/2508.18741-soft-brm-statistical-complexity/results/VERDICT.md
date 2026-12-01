# Verdict: claim from Table 6, Appendix E of arXiv 2508.18741 — VERIFIED

**Paper:** "Statistical Complexity of Soft Bellman Residual Minimization" (NeurIPS 2026), https://arxiv.org/abs/2508.18741
**Author code:** https://github.com/jajajang/soft-brm-stability @ commit `9694ceb6a0213187a74880d7ace3773975bb3f95`
**Reproduction:** seed-0 exact rerun (bit-level match, see below) + seed-1 independent repetitions (50 reps per (n, H)), pure NumPy on 8 vCPU; plus a seed-1 T=80,000 confirmation run.

## Exactness of the seed-0 rerun

Over all 28 configs x 6 metrics x 50 repetitions, the largest absolute difference between our seed-0
rerun and the authors' raw `results_iid.jsonl` / `results_traj.jsonl` is **9.3e-13** (float noise from a
different NumPy/BLAS build; NumPy 2.5.5 here, versions unpinned upstream). The seed-0 summary
reproduces the paper's Tables 5 and 6 to every displayed digit.

## Falsification criteria, checked literally

1. *Slope CI excludes -1/2* — **passed for all 8 curves** (4 regimes x 2 seed sets). Every MSBE CI upper
   bound is at most -0.9184, far from -1/2.
2. *n x excess MSBE grows steadily with n* — **not observed**. n x MSBE over n >= 200 stays in
   [0.385, 0.443] (seed 0, H=16 i.i.d. — exactly the claim's interval) and [0.374, 0.491] (seed 1),
   with max/min ratios 1.15-1.35 and no monotone trend.
3. *Seed-1 caveat, explained by the data:* the literal criterion "the H=16 i.i.d. interval excludes -1"
   is tripped at seed 1 — its full-range interval is [-0.9977, -0.9205] (H=32: [-0.9999, -0.9184]).
   The data attribute this to the n=6400 point, not to a slower rate. At the fixed budget T = 40,000
   the SGDA output's MSBE is **24-28% above the exact empirical minimizer at n = 6400**
   (SGDA/oracle 1.24 for seed 1 H=16, 1.27 for seed 0 H=16), against **0-7% for n <= 1600**, and it is
   still falling between T = 20k and 40k (ratio **0.875** for seed 1 H=16). That is the residual
   optimization error — the 1/T term of Theorem 5 — which Appendix E itself reports at n = 6400
   ("within 33% at n = 6400, where residual optimization error becomes visible"). Excluding n = 6400,
   the seed-1 slopes are **-1.006 [-1.054, -0.958] (H=16)** and **-1.000 [-1.054, -0.949] (H=32)**,
   both containing -1, and the exact empirical minimizer behaves the same way (full-range oracle
   slope -1.017 [-1.055, -0.979]).

### Direct confirmation: seed 1 at T = 80,000

Rerunning seed 1 (i.i.d., H in {16, 32}, n in {3200, 6400}, same per-config seeds, so identical data,
initializations and minibatch sequences) with twice the iteration budget halves the effect, exactly as
a 1/T term predicts:

| Config | n x MSBE at T=40k (SGDA/oracle) | n x MSBE at T=80k (SGDA/oracle) |
|---|---|---|
| H=16, n=3200 | 0.406 (1.14) | 0.373 (1.05) |
| H=16, n=6400 | 0.491 (1.24) | 0.435 (1.10) |
| H=32, n=3200 | 0.382 (1.11) | 0.368 (1.07) |
| H=32, n=6400 | 0.471 (1.23) | 0.413 (1.08) |

At T = 80k the n=6400 values are back inside the paper's claimed range and the excess over the exact
minimizer is down to 8-10% and still shrinking. The T=40k checkpoints of this run match the seed-1
full study bit-for-bit (same seeds), confirming the comparison is apples-to-apples. Raw results:
`T80k/results_T80000.jsonl`.

## Verdict

**Verified.** The stated setup reproduces the paper's numbers exactly at seed 0 (slope -1.00,
95% bootstrap interval [-1.048, -0.954], n x excess MSBE in [0.385, 0.443] for H=16 i.i.d.) and an
independent 50-repetition set at seed 1 gives slopes between -0.96 and -1.04 with every interval
excluding -1/2 by a wide margin. The apparent deviation of the seed-1 H=16/H=32 intervals from -1 is
fully accounted for by the residual optimization error at fixed T (Theorem 5's 1/T term): it is
confined to the n=6400 endpoint, and doubling T removes it. The claimed n^-1 excess-MSBE rate — as
opposed to the n^-1/2 of prior bounds — is supported for all widths (8/16/32) and both data regimes.

## Environment

- Python 3.12.16, NumPy 2.5.5, matplotlib 3.11.2 (see `environment.txt` for pip freeze)
- Author code unmodified at commit 9694ceb; `OMP_NUM_THREADS=1`, `--procs 8` (8 vCPU),
  per-config seed = `--seed + 1000*H + n`; the MDP is always built with seed 0.
