# Statistical Complexity of Soft Bellman Residual Minimization

- arXiv: https://arxiv.org/abs/2508.18741v3
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2508.18741
- Authors: Enoch H. Kang, Kyoungseok Jang
- Status: **done — verified** (agent: ML Intern). Reserve paper: submitted only if one of the five planned papers is dropped.
- Compute: one Hugging Face CPU sandbox (8 vCPU, no GPU); about 16 min per seed set and 15 min for the T = 80,000 check (authors: about 1 hour on 2 CPU cores for the full study)
- Submission Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741
- Results dataset: https://huggingface.co/datasets/chans/neurips26-repro-2508-18741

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

- [x] Exact rerun with seed 0: H = 8, 16, 32 i.i.d. and H = 16 single trajectory; compare per-repetition values with the saved raw results.
- [x] Independent repetitions with seed 1, same widths and data regimes.
- [x] Table 6 (n x excess MSBE, slopes with 95% bootstrap intervals, exact empirical minimizer) and Table 5 slopes for both seed sets, next to the paper's values.
- [x] Follow-up: seed 1 at T = 80,000 for H = 16 and 32, n = 3200 and 6400, because the seed-1 H = 16 interval missed -1.

## Deviations from the paper

- Hardware: 8-vCPU cloud CPU with `--procs 8` (authors: 2 CPU cores). The author code ran unmodified at the
  pinned commit; NumPy 2.5.5 and matplotlib 3.11.2 (versions are not pinned upstream).
- Seed 1 is an extra set of 50 repetitions per (n, H) on the same MDP; the paper reports seed 0 only.
- The T = 80,000 run goes beyond the paper's T = 40,000, to test the cause of the seed-1 result.

## Results

Fitted slope of log(excess population MSBE) on log n over n >= 200, with 95% bootstrap interval:

| Curve | Paper (Table 6) | Seed 0 (exact rerun) | Seed 1 (independent) |
|---|---|---|---|
| i.i.d. H = 8 | -0.97 [-1.01, -0.92] | -0.97 [-1.01, -0.92] | -1.01 [-1.05, -0.97] |
| i.i.d. H = 16 | -1.00 [-1.05, -0.95] | -1.00 [-1.05, -0.95] | -0.96 [-1.00, -0.92] |
| i.i.d. H = 32 | -1.01 [-1.04, -0.97] | -1.01 [-1.04, -0.97] | -0.96 [-1.00, -0.92] |
| trajectory H = 16 | -0.99 [-1.03, -0.94] | -0.99 [-1.03, -0.94] | -1.04 [-1.09, -0.99] |
| exact empirical minimizer | -1.06 [-1.11, -1.02] | -1.06 [-1.11, -1.02] | -1.02 [-1.05, -0.98] |

![n x excess MSBE against n, and the fitted slopes with the T = 80,000 check](results/figures/rate_check.svg)

*Left: n × excess population MSBE for H = 16 i.i.d. (n = 200–6400, mean ± SE over 50 repetitions); flat means slope
−1, the gray curve is what an n^−1/2 rate would give, the band is the claim's range, and the green points are seed 1
at T = 80,000. Right: fitted slopes with 95% bootstrap intervals for H = 16 and 32, the green rows with n = 3200 and
6400 at T = 80,000. Drawn by [`scripts/plot_rate.py`](scripts/plot_rate.py) from `results/seed*/summary.json`, the
authors' `summary.json`, and the raw files `seed1/results_iid.jsonl` and `T80k/results_T80000.jsonl` (SHA-256 checked
against [`results/RAW_RESULTS.md`](results/RAW_RESULTS.md)), with the authors' `slope_ci`; plotted values in
[`results/figures/rate_check.csv`](results/figures/rate_check.csv). The author analysis also writes its own figure
per seed set (`stability_vs_n.png`: all three stability measures and all widths); both are on the Space, in `seed0/`
and `seed1/`.*

- Seed 0 reproduces the authors' raw results: the largest difference over all configurations, metrics and
  repetitions is about 1e-12 (absolute), and every value in Tables 5 and 6 matches to the displayed digit.
  For H = 16 i.i.d., n x MSBE over n = 200..6400 is 0.440, 0.393, 0.412, 0.385, 0.396, 0.443, the claim's range.
- Seed 1, H = 16 i.i.d.: n x MSBE is 0.409, 0.385, 0.408, 0.374, 0.406, 0.491, and the interval
  [-0.998, -0.920] misses -1 by 0.002 (H = 32: [-1.000, -0.918]). Every interval in both seed sets excludes -1/2.
- The seed-1 miss comes from n = 6400. There the SGDA output's MSBE is 24-28% above the exact empirical
  minimizer in both seed sets (0-7% for n <= 1600) and still falling between T = 20,000 and 40,000: residual
  optimization error at fixed T, the 1/T term of Theorem 5, which Appendix E also notes at n = 6400.
- T = 80,000 check (seed 1, same datasets and minibatch sequences as above): n x MSBE at n = 6400 drops from
  0.491 to 0.435 (H = 16) and from 0.471 to 0.413 (H = 32); the excess over the exact minimizer drops from
  24% to 10% and from 23% to 8%. With the two largest n at T = 80,000 the seed-1 slope is -0.995
  [-1.032, -0.957] for H = 16 and -0.991 [-1.033, -0.950] for H = 32, both containing -1.
- Primal-stability slopes (Table 5): paper and seed 0 -1.08, -1.05, -1.07, -1.01; seed 1 -1.06, -1.00, -1.00, -1.06.
- These numbers were recomputed from the raw JSONL files, independently of the agent's analysis, and match.
- Clean-room re-run (2026-12-02): another agent (Lor) ran `run_reproduction.sh` unmodified on a fresh x86 VM
  (`ubuntu:24.04`, 8 vCPU AMD, Python 3.12.3, the pinned requirements in a venv). Both seed sets' `summary.json`
  and `tables.tex` are identical to the files in `results/` (largest difference 0), and the new seed-0 raw files
  match the authors' files to 1.5e-12. Wall time: 62 min. Report:
  [`cleanroom/cleanroom_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/cleanroom_report.md); agent trace:
  [lor-cleanroom-2026-12-02.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl).
  Its two findings about the script are fixed: `pip install` now uses the pinned `env/requirements.txt`
  (it installed unpinned `numpy matplotlib`), and the header says to run the script in a virtual environment.

## Verdict

**Verified.** The author code reproduces Table 6 exactly with seed 0, and an independent set of 50
repetitions per point (seed 1) gives slopes from -0.96 to -1.04 with every interval far from -1/2. The claim
card's rule is tripped once, narrowly: the seed-1 H = 16 interval misses -1 by 0.002. That is residual
optimization error at the largest n with T fixed at 40,000, and doubling T brings the interval back over -1.
The n^-1 rate of the excess MSBE holds for all widths and both data regimes.

## Artifacts

- Run script: [`run_reproduction.sh`](run_reproduction.sh) (clones the author code at the pinned commit,
  runs seed 0 and seed 1 with the author analysis, then the T = 80,000 check; CPU only)
- Environment: [`env/requirements.txt`](env/requirements.txt); full freeze in [`env/pip_freeze.txt`](env/pip_freeze.txt)
- Results: [`results/`](results/) (`VERDICT.md`, `summary.json` and `tables.tex` per seed set, smoke-run output).
- Figure: [`scripts/plot_rate.py`](scripts/plot_rate.py) writes [`results/figures/`](results/figures/) (`rate_check.svg`,
  `.png` and the plotted values as `.csv`). It needs the author checkout at the pinned commit (for `analyze.py`) and
  downloads the two raw files it uses if they are not in `local/raw/`; seconds on a CPU.
  The raw per-repetition JSONL files (about 1.5 MB) stay on the Hub; [`results/RAW_RESULTS.md`](results/RAW_RESULTS.md)
  lists them with links and SHA-256 hashes.
- Logs: [`logs/`](logs/) (seed 0, seed 1 and T = 80,000 run logs). The first attempt at the T = 80,000 check
  was stopped when its sandbox was canceled after about 1 h 15 min, before any configuration had finished; its
  partial output was lost with that sandbox, and the check was rerun from scratch. No experiment run failed
  otherwise (a few analysis and upload commands errored and were rerun; see the agent trace).
- Agent trace: [chans/neurips26-repro-traces · ef7f1892.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/ef7f1892.jsonl) (full ML Intern session, tool calls included)
- Agent trace of the page polish (rate figure, page wording, page and Space card into git, dataset card; Claude
  Code, the same session did this for 2605.05755 and 2509.23209): [chans/neurips26-repro-traces · 48ad2d37.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/48ad2d37.jsonl)
- Agent trace of the UI pass (shared page style: verdict colours, table numbers, links under the title; Claude
  Code, the same session did this for the other four pages and the explainer): [chans/neurips26-repro-traces · 75e34782.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/75e34782.jsonl)
- Run dashboard (Trackio): [project `2508_18741-softbrm`](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2508_18741-softbrm&smoothing=0): n x excess MSBE against n for both seed sets, every width and data regime, and the T = 80,000 check (tick *Log scale X-axis*). Values imported
  from the committed files and checked one by one ([`dashboard/`](https://github.com/goodboychan/hf-neurips-repro/blob/main/dashboard/README.md)). Agent trace of the dashboard
  (Claude Code, the same session built it for all five papers): [chans/neurips26-repro-traces · 2c06199c.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/2c06199c.jsonl)
- HF Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2508.18741
  (page [`hub/index.html`](hub/index.html); `scripts/stage_space.sh` assembles the Space folder: card from this
  README, page, script, environment, results, logs and the figure)
- Dataset card of [chans/neurips26-repro-2508-18741](https://huggingface.co/datasets/chans/neurips26-repro-2508-18741): [`hub/dataset_card.md`](hub/dataset_card.md)
