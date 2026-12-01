# Statistical Complexity of Soft Bellman Residual Minimization

- arXiv: https://arxiv.org/abs/2508.18741v3
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2508.18741
- Authors: Enoch H. Kang, Kyoungseok Jang
- Status: **reserve** (used only if one of the five planned papers is dropped)
- Agent: ML Intern
- Compute: CPU only (NumPy). The authors report about 1 hour on 2 CPU cores for the full study.

## Claim (from the hackathon claim list)

> On the 5-state, 3-action soft MDP with i.i.d. data and width-16 networks, the excess population MSBE of the SGDA output decays as n^-1: the fitted log-log slope over n = 200..6400 is -1.00 (95% bootstrap interval [-1.05, -0.95]), n x excess MSBE stays between 0.385 and 0.443, and every width and data regime has a slope interval that excludes -1/2.

Source in the paper: Table 6, page 28 (Appendix E)

## Reproduction details (from the claim list)

- **Metric**: n x excess population MSBE (mean +/- standard error over 50 repetitions) and the fitted slope of log(excess MSBE) vs log n over n >= 200, with a 95% bootstrap interval over repetitions
- **Compared against**: Observed decay rate of the SGDA output's excess MSBE vs the theorem's predicted n^-1 rate and the n^-1/2 rate of prior bounds, across widths H = 8/16/32, i.i.d. vs single-trajectory data, and against the exact empirical minimizer
- **The claim is falsified if**: Rerunning the stated setup gives a fitted slope (n >= 200) whose 95% bootstrap interval excludes -1 or includes -1/2 for H = 16 i.i.d. data, or n x excess MSBE grows steadily with n (for example, a clear upward trend from 0.44 at n = 200 to well above 1 at n = 6400).
- **Author code**: https://github.com/jajajang/soft-brm-stability (pinned at commit 9694ceb6a0213187a74880d7ace3773975bb3f95)
- **Compute the authors report**: about 1 hour on 2 CPU cores for the full numerical study (NumPy on CPU, Appendix E).

## Notes from reading the author code

- The repository holds the experiment script, the analysis script and the authors' raw per-repetition
  results (`results_iid.jsonl`, `results_traj.jsonl`) and `summary.json`. The saved summary matches
  Table 6: for H = 16 i.i.d. the slope is -1.001 [-1.048, -0.954] and n x MSBE over n >= 200 is 0.440,
  0.393, 0.412, 0.385, 0.396, 0.443.
- `--seed` shifts only the per-repetition seeds (seed + 1000*H + n); the MDP is always built with seed 0.
  A rerun with seed 0 should reproduce the saved results; seed 1 gives independent repetitions on the
  same MDP.
- `analyze.py` writes `summary.json` and the figure into the working directory, so it has to run
  outside the author checkout to keep the saved files for comparison.

## Plan

The task given to ML Intern is in [`ml_intern_task.md`](ml_intern_task.md).

- [ ] Exact rerun with seed 0: H = 8, 16, 32 i.i.d. and H = 16 single trajectory; compare per-repetition values with the saved raw results.
- [ ] Independent repetitions with seed 1, same widths and data regimes.
- [ ] Table 6 (n x excess MSBE, slopes with 95% bootstrap intervals, exact empirical minimizer) and Table 5 slopes for both seed sets, next to the paper's values.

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
- Agent trace: _TBD_ (to be pushed to `chans/neurips26-repro-traces`)
- HF Space: _TBD_ (`chans/neurips26-repro-2508.18741`)
