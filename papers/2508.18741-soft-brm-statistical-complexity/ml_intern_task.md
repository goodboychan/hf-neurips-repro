Reproduce or falsify this claim from the NeurIPS 2026 paper "Statistical Complexity of Soft Bellman Residual Minimization" (https://arxiv.org/abs/2508.18741).

Claim (Table 6, Appendix E, page 28): On the 5-state, 3-action soft MDP with i.i.d. data and width-16 networks, the excess population MSBE of the SGDA output decays as n^-1: the fitted log-log slope over n = 200..6400 is -1.00 (95% bootstrap interval [-1.05, -0.95]), n x excess MSBE stays between 0.385 and 0.443, and every width and data regime has a slope interval that excludes -1/2.

Metric: n x excess population MSBE (mean +/- standard error over 50 repetitions) and the fitted slope of log(excess MSBE) vs log n over n >= 200, with a 95% bootstrap interval over repetitions
Compared against: the theorem's predicted n^-1 rate and the n^-1/2 rate of prior bounds, across widths H = 8/16/32, i.i.d. vs single-trajectory data, and the exact empirical minimizer
The claim is falsified if: Rerunning the stated setup gives a fitted slope (n >= 200) whose 95% bootstrap interval excludes -1 or includes -1/2 for H = 16 i.i.d. data, or n x excess MSBE grows steadily with n (for example, a clear upward trend from 0.44 at n = 200 to well above 1 at n = 6400).
Author code: https://github.com/jajajang/soft-brm-stability (pinned at commit 9694ceb6a0213187a74880d7ace3773975bb3f95)
Compute the authors report: about 1 hour on 2 CPU cores for the full study (NumPy only, no GPU).

Notes from reading the author code (please verify them yourself):
- The README lists the exact commands. brm_stability.py runs one (width, n) job per process; --procs sets the number of processes, so 8 vCPUs make the full study much faster. This is pure NumPy: use a CPU sandbox or job, not a GPU.
- --seed only shifts the per-repetition seeds (data, initialization, minibatch indices, replaced index): each job uses seed + 1000*H + n. The MDP itself is always built with seed 0. So --seed 0 should reproduce the authors' raw results_iid.jsonl / results_traj.jsonl almost exactly, and --seed 1 gives an independent set of 50 repetitions per n on the same MDP.
- analyze.py writes summary.json, tables.tex and the figure into the current directory (it needs matplotlib). Run it in a separate output directory so the authors' saved summary.json and figures stay untouched for the comparison.
- brm_stability.py opens --out in append mode and the summaries keep the last row per (width, n), so always write to a new, empty output file.
- For paper-faithful tables use make_appendix.py: its Table 6 oracle column is the H = 16 exact empirical minimizer, while analyze.py's tables.tex puts the first width (H = 8) there.
- n = 100 is excluded from the fits in the paper (some datasets miss a state-action pair); the claim's range is n >= 200.
- The claim also says every width and data regime has a slope interval that excludes -1/2, so it needs H = 8 and 32 (i.i.d.) and the H = 16 single-trajectory run, not only H = 16 i.i.d.
- requirements are not pinned in the repo: record the exact Python and NumPy versions (pip freeze).

Please:
1. Read Section 4 and Appendix E of the paper and the author code at the pinned commit.
2. Time one short job first, then run:
   a. Exact rerun with --seed 0: widths 8, 16, 32 on i.i.d. data and width 16 on a single trajectory (the README commands, into new output files). Compare per-repetition values with the authors' raw results files and report the largest difference.
   b. Independent repetitions with --seed 1: the same widths and data regimes.
   Run analyze.py on each set in its own directory. Keep the runs in the foreground or poll the sandbox at least every 30 minutes, so it is not stopped by its idle timeout, and push results to a dataset as they finish.
3. Report Table 6 for both seed sets (n x excess MSBE with SE for every n, slope and 95% bootstrap interval for every width and data regime, and the exact empirical minimizer column) next to the paper's values, plus the slopes for primal stability (Table 5). Then give the verdict (verified, falsified or inconclusive) with a short reason.
4. Put everything in a public Space for the hackathon submission: one script that runs the experiment end to end, the exact environment, the results, the full logs of every run (failed runs too) and the verdict. Ask me before creating the Space. Use the name chans/neurips26-repro-2508.18741 and do not create any other Space.
