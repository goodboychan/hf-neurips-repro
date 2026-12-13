# Is Backpropagation Optimal? When Synthetic Gradients Improve Sample Efficiency

> **Plain-words summary**
>
> - **The claim.** On the MNIST contextual bandit with noisy rewards, a network trained with synthetic gradients
>   (sgprop) earns more reward than one trained with backprop (+0.08 to +0.11 at steps 400-1000, 3 seeds), and its
>   gradient-estimation MSE is about 18 times lower.
> - **What we ran.** The authors' released code at the paper's settings, 40 seeds on Modal, judged by a test fixed
>   before the runs.
> - **What we found.** sgprop is ahead by about 0.03 at steps 200-400 and level with backprop at steps 600-1000. The
>   paper's gaps are above every 95% upper bound, and none of the 9,880 three-seed subsets of our 40 seeds reaches
>   them at all four steps 400-1000.
> - **Not tuned on the seeds we report.** Seeds 0-9 chose the SG learning rate; seeds 10-39 tested it.
> - **Kind of problem, reward (falsified): the paper's table does not match its released code.** The paper's Table 4
>   reward gap does not come out of the released code at the stated settings. We ran 40 seeds and found no bug in
>   the code; the runs do not show where the paper's numbers came from.
> - **Kind of problem, MSE: a measurement problem.** The number reproduces (19.6 times here), but an estimator that
>   always outputs zero gets a lower MSE than both methods, so it measures how large the estimates are, not how
>   accurate they are ([*What the MSE number measures*](#what-the-mse-number-measures)).

Reproduction of the Table 4 reward claim of [arXiv 2605.27946](https://arxiv.org/abs/2605.27946v2) with the authors'
code ([jackyzyb/sgprop](https://github.com/jackyzyb/sgprop) at `fb5c6e6`), rerun on Modal.
**Verdict: falsified (reward part). The gradient-MSE number reproduces, but it does not show more accurate gradients:
on the same runs, an estimator that always outputs zero has a lower MSE than both sgprop and backprop
([*What the MSE number measures*](#what-the-mse-number-measures)).**

> **Claim** (Table 4, Appendix K.1). On the MNIST contextual bandit with noisy rewards, a SparseNet trained with
> synthetic gradient propagation (sgprop; fixed λ = 0.5, same samples and learning rate as backprop) reaches a higher
> clean evaluation reward than the same SparseNet trained with backpropagation at every checkpoint: 0.474 ± 0.0065 vs.
> 0.363 ± 0.0091 at step 600 and 0.602 ± 0.027 vs. 0.521 ± 0.02 at step 1000 (3 seeds). Its per-sample
> gradient-estimation MSE is about 18x lower at step 1000.
>
> **What we find.** Over 40 seeds of the official code at the Table 4 settings, same-batch sgprop at the best SG
> learning rate is ahead of backprop by about 0.03 at steps 200-400 and level with it at steps 600-1000; the paper's
> gaps (+0.08 to +0.11 at steps 400-1000) lie above every 95% upper bound of a test fixed before the runs. Allowing for
> the paper's own SEMs, the difference is clear at steps 400-800 and marginal at step 1000 (p about 0.035). Seed choice
> does not explain the difference: at one step alone the paper's gap lies inside the spread of 3-seed subsets (gray in
> the figure), but no 3-seed subset of the 40 seeds reaches it at all four steps 400-1000 together (0 of 9,880), and
> the paper's error bars are 1.2-4.6 times smaller than the median 3-seed SEM of this code. Neither the SG learning rate, the entropy coefficient nor the device explains it, nor
> one SG step per policy step (the paper's description) instead of the sweep script's two (an independent reviewer's
> check), nor `train.py`'s default policy lr 3e-3 for sgprop (40 seeds: sgprop then falls behind backprop), nor the
> authors' main-experiment script at the main experiments' SG lr (sgprop hardly learns there; *Root-cause check*),
> and we found no bug in the code that would. The kind of problem: the paper's Table 4 does not match what its released code produces at the
> stated settings, and our runs do not show where the paper's numbers came from.

Reward gap sgprop minus backprop. Ours: sg_same at SG lr 3e-5 (chosen on seeds 0-9 by the author summarizer's rule),
paired by seed on the held-out seeds 10-39 (*Primary test* below):

| | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|
| paper (3 seeds) | +0.109 | +0.111 | +0.094 | +0.081 |
| ours (30 seeds) | +0.032 | +0.003 | +0.012 | +0.003 |
| ours, 95% t-interval | [+0.005, +0.059] | [-0.030, +0.037] | [-0.024, +0.047] | [-0.029, +0.035] |
| paper's gap above the upper bound | yes | yes | yes | yes |

Gradient-estimation MSE at step 1000 (x10^-3, 40 seeds): backprop 359.3 ± 11.9, sg_same lr 3e-5 18.3 ± 0.5, 19.6 times
lower (paper: 380 ± 15 and 21.0 ± 0.73, about 18 times). On the same runs an estimator that always outputs zero scores
0.82 (backprop runs) and 0.59 (sgprop runs), 440 and 31 times lower: the MSE mainly measures how large the per-sample
estimates are, and sgprop's estimates point no closer to the target than backprop's
([*What the MSE number measures*](#what-the-mse-number-measures); point raised by another entry in this hackathon).

**Re-run** (from this folder; details in [*Re-run on Modal*](#re-run-on-modal)):

| Level | What it does | Needs | Time | Cost | Command | Last line it prints |
|---|---|---|---|---|---|---|
| a | Recomputes the tables and both figures' values from the committed CSV files and compares them with the committed outputs | no Modal; Python 3.12, CPU | about 2 s | none | `pip install -r env/requirements.txt -r env/requirements-analysis.txt && python scripts/recompute_from_csv.py` | `Subsets whose gap reaches the paper's at all four steps 400-1000: 0 of 9,880 at SG lr 3e-5 (...)`, after `13 of 13 outputs match the committed files.` |
| b | Runs backprop and sgprop (SG lr 3e-5), seeds 0-9, prints the gap table and the claim's own check, and compares the table with the committed one | Modal, 20 CPU containers | about 9 min | $0.13 at list price; billed $0.22 (2 Dec) and $0.20 (6 Dec) | `pip install modal==1.7.0 && modal setup && bash falsify.sh` | `PASS: matches the committed results/modal/quick_cpu2_report.md (14 lines, the same words; 66 of 66 numbers identical, tolerance 0.001). Claim's rule (higher at every step 400-1000): does not hold (higher at 1 of 4 steps).` |
| c | The full reproduction: the authors' Table 4 sweep (48 runs, T4), the 40 seeds (240 runs, CPU), then the aggregation | Modal, after the install of level b | about 17 min for the two sweeps at the same time, then about 2 min | $1.36 + $2.12 at list price for the run time; the whole follow-up was billed $5.34 | `modal run modal_app.py::table4`, `modal run modal_app.py::seeds`, then `modal run modal_app.py::aggregate` | `wrote 31 files under results/modal/` |

![Per training step, the paper's reward gap (sgprop minus backprop) with ± 1 SE next to ours with its 95% interval, over the distribution of the gap in all 3-seed subsets](results/figures/gap_vs_paper.svg)

Orange: the paper's gap ± 1 SE. The SE is that of the difference, sqrt(SEM_sgprop² + SEM_backprop²) from Table 4's
per-arm SEMs, as in `scripts/paper_sem_check.py` (review item 1.3); with 3 seeds per arm it has only 2 degrees of
freedom, so it is drawn as ± 1 SE, not as a 95% interval. Blue: our gap on the held-out seeds 10-39 with its 95% t-interval. Gray: the gap of every
3-seed subset of seeds 0-39 at the same SG lr (9,880 subsets), one step at a time. At a single step 400-1000 the
paper's gap sits inside this spread (1-5% of subsets reach it), so the overlap of one violin is not "within noise": no
subset reaches the paper's gap at all four steps 400-1000 together (0 of 9,880). Drawn by [`scripts/plot_gap.py`](scripts/plot_gap.py)
from [`results/modal/seeds_cpu2/analysis/`](results/modal/seeds_cpu2/analysis/); values in
[`results/figures/gap_vs_paper.csv`](results/figures/gap_vs_paper.csv).

## Re-run on Modal

Tested with the Modal client 1.7.0 (`pip install modal==1.7.0 && modal setup`), on 2026-12-02 (level b, 16:29 UTC);
the original runs used client 1.6.4. The image is Python 3.12 (Modal 1.7.0 refuses Python 3.10 images), torch 2.5.1,
the author code at `fb5c6e6` and MNIST, built from [`modal_app.py`](modal_app.py).

**a. No Modal: recompute the tables and the figures from the committed CSV files** (CPU, about 2 s):

```bash
pip install -r env/requirements.txt -r env/requirements-analysis.txt   # pandas, numpy, scipy, matplotlib; no torch
python scripts/recompute_from_csv.py
```

[`scripts/recompute_from_csv.py`](scripts/recompute_from_csv.py) runs the committed analysis scripts, unchanged, on
the per-run rows of the 240 runs of the 40-seed sweep and of the 48 Table 4 runs: the 40-seed tables, the primary
test, the 3-seed subsets, the table of `falsify.sh`, the Table 4 comparison, the gap figure, the zero-estimator
analysis of [*What the MSE number measures*](#what-the-mse-number-measures) (from its committed per-run files in
[`results/mse_baseline/`](results/mse_baseline/)) and the MSE figure. It compares every output
with the committed file (the Table 4 comparison with both the Modal copy and the HF-run copy
[`results/table4_comparison.md`](results/table4_comparison.md), verdict lines included) and prints `13 of 13 outputs
match the committed files` (two CSV files match to 1.4e-17, the last bit of a float, when run on an ARM CPU). It ends with a summary from the recomputed files: the claim's own check
on the `falsify.sh` table (higher at 1 of 4 steps, so the rule does not hold) and the 3-seed subsets (none of 9,880
reaches the paper's gap at all four steps 400-1000). Measured: 1.7-2.0 s on a local aarch64 CPU, Python 3.12 (0.9 s before the zero-estimator steps); 1.7 s in the current
[`logs/recompute_from_csv.log`](logs/recompute_from_csv.log). The zero-estimator analysis (3 Dec, post hoc) added three
outputs: its report, its summary table and the MSE figure's values. Before the review fixes of 3 Dec it compared 9: `aggregate.py`
looked up backprop under the SG lr `"na"` while the manifests say `"none"`, so it silently skipped the four "reward gap
... NOT higher" lines and the MSE ratio of the Table 4 comparison, and the committed Modal copy lacked them. Found by
the independent review ([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md) item 1.2); fixed, the Modal copy
regenerated from the committed rows, and the HF-run copy added as the tenth comparison (*Pre-registration*).

**b. `bash falsify.sh`: the short Modal check** (20 CPU containers, 1 core and 2 threads each): backprop and sg_same
at SG lr 3e-5, seeds 0-9, then the gap table and the claim's own check. Measured: 8 min 29 s and $0.13 at list price
for the run time (client 1.6.4, 2026-12-02); with client 1.7.0 (2026-12-02, 16:29 UTC): 8 min 54 s for the whole script, 507 s for the runs, and $0.13 at list price for the run time, billed $0.22 (CPU $0.16, memory $0.06). It prints
([`results/modal/quick_cpu2_report.md`](results/modal/quick_cpu2_report.md)):

| Step | backprop | sg_same lr 3e-5 | gap | 95% t-interval | paper gap |
|---|---|---|---|---|---|
| 400 | 0.294 ± 0.013 | 0.330 ± 0.014 | +0.036 | [-0.013, +0.085] | +0.109 |
| 600 | 0.400 ± 0.015 | 0.426 ± 0.014 | +0.026 | [-0.018, +0.070] | +0.111 |
| 800 | 0.482 ± 0.018 | 0.481 ± 0.023 | -0.000 | [-0.070, +0.069] | +0.094 |
| 1000 | 0.546 ± 0.016 | 0.538 ± 0.019 | -0.009 | [-0.071, +0.054] | +0.081 |

and ends with `Claim's rule (higher at every step 400-1000): does not hold (higher at 1 of 4 steps). The paper's gap
is above the upper 95% bound at 4 of 4 steps.` A second run on the same Modal account reuses the finished runs on the
Volume `sgprop-2605-27946-runs`; add `--sweep <new name>` to run them again.

**Pass/fail check.** At the end, `falsify.sh` runs [`scripts/check_rerun.py`](scripts/check_rerun.py) on the
printed output: it compares the report, line by line, with the committed
[`results/modal/quick_cpu2_report.md`](results/modal/quick_cpu2_report.md) (copied before the run, because `quick`
rewrites `results/modal/<sweep>_report.md`, and checked by its SHA-256) and prints one line, `PASS: ...` or
`DIFF: ...` (exit status 1). The words of every line (settings, steps, "higher" or "NOT higher", "does not hold")
must be identical, and each of the 66 numbers must lie within 0.001 of the committed one. The tolerance is one
unit in the last printed digit: x86 CPUs differ by about 1e-7 per run in reward (*Independent re-runs*: within 1e-7,
6.1e-8 and 3.05e-8, and 1.2e-7 in the end-to-end test below), every number in the table is a mean, a difference, an SEM or an interval bound over the 10 runs
(the bootstrap uses a fixed generator seed), and at 3 decimals a move of that size changes a printed number only
next to a rounding boundary, by 0.001. Other settings (`--sg-lr`, `--seeds`) give DIFF, because the check compares
with the committed run. Local tests ([`scripts/test_check_rerun.py`](scripts/test_check_rerun.py), output in
[`logs/check_rerun_test.log`](logs/check_rerun_test.log)): the committed report, the client 1.7.0 rerun's report
and its full Modal console output give PASS; a copy with one value changed gives DIFF; a value moved by 0.001 gives
PASS; a changed "NOT higher", other settings, a cut-off report and a reference that is not the committed file are
caught; and `falsify.sh` itself, run with a stand-in for `modal` that prints the recorded rerun, ends with PASS
(exit 0), or with DIFF (exit 1) when one value is changed. End to end on Modal (6 Dec, client 1.7.0,
`bash falsify.sh --sweep quick_cpu2_check1206`, so that the 20 runs ran again): 8 min 51 s, a report byte-identical
to the committed one, and the PASS line above, exit 0 (*Independent re-runs*).

**c. Full reproduction:** the authors' Table 4 sweep on T4, the 40 seeds on CPU, and the aggregation (author
summarizer, Table 4 tables, parity with the HF runs, 40-seed analysis; outputs to `results/modal/`):

```bash
modal run modal_app.py::table4      # 48 runs, seeds 0-2, one T4 container per run
modal run modal_app.py::seeds       # backprop and sg_same at 5 SG lrs, seeds 0-39: 240 runs on CPU
modal run modal_app.py::aggregate   # needs both sweeps on the Volume
```

| step | runs | hardware | wall time | run time, sum | cost at list price for the run time |
|---|---|---|---|---|---|
| `table4` | 48 | T4, 1 core | 16 min | 7,258 s | $1.36 |
| `seeds` | 240 | CPU, 1 core, 2 threads | 10 min | 96,085 s | $2.12 |
| `aggregate` | 1 | CPU, 2 cores | about 2 min | | |

The two sweeps can run at the same time (about 17 min wall time in all). Billed cost of the Modal follow-up on
2026-12-02 (probe, both sweeps, `quick`, two aggregations): $5.34 by `modal billing report` (T4 $1.36, CPU $2.94,
memory $1.04); CPU was billed at about twice the requested core-seconds (*Cost* below). With the client 1.7.0 rerun
of `falsify.sh` ($0.22), the Modal work up to 2 Dec cost $5.56; the open lead of 3 Dec (*Open lead*) added
$3.39, and the end-to-end test of the PASS/DIFF check on 6 Dec $0.20: **$9.15 in all** (budget $20).

## Independent re-runs

- HF T4 sandbox (ML Intern, `run_all.sh`) against Modal T4 (`table4`): all 48 `evaluations.csv` files are
  byte-identical; the largest difference is 0 in reward and in MSE
  ([`parity_hf.md`](results/modal/table4_t4/parity/parity_hf.md)).
- Modal CPU containers: `quick` reran 20 of the 240 runs of `seeds` (seeds 0-9 at lr 3e-5) on other containers;
  rewards agree to within 1e-7 and MSEs to a relative 4e-7. The 240 runs ran on three clouds and on AMD and Intel
  CPUs, with and without AVX-512.
- Modal client 1.7.0 (2026-12-02, 16:29 UTC): `bash falsify.sh --sweep quick_cpu2_modal170` ran the 20 `quick`
  runs again on new containers (17 AMD, 3 Intel with AVX-512). The printed report is byte-identical to the committed
  one ([`quick_cpu2_modal170_report.md`](results/modal/quick_cpu2_modal170_report.md)); per run, rewards agree with
  the earlier runs to within 6.1e-8 and MSEs to a relative 6.8e-7
  ([`quick_cpu2_modal170_vs_earlier.md`](results/modal/quick_cpu2_modal170_vs_earlier.md)).
- End-to-end test of the PASS/DIFF check (2026-12-06, 09:39 UTC, client 1.7.0): `bash falsify.sh --sweep
  quick_cpu2_check1206` ran the 20 `quick` runs again on new containers (18 AMD and 2 Intel CPUs, 3 with AVX-512),
  took 8 min 51 s (507 s for the runs) and ended with `PASS: matches the committed
  results/modal/quick_cpu2_report.md (14 lines, the same words; 66 of 66 numbers identical, tolerance 0.001)`, exit
  0. The printed report is byte-identical to the committed one
  ([`quick_cpu2_check1206_report.md`](results/modal/quick_cpu2_check1206_report.md)); per run, rewards agree with
  the three earlier runs of the same 20 settings to within 1.2e-7 and MSEs to a relative 6.8e-7
  ([`quick_cpu2_check1206_vs_earlier.md`](results/modal/quick_cpu2_check1206_vs_earlier.md); console output in
  [`logs/modal/console/quick_check1206_console.log`](logs/modal/console/quick_check1206_console.log)).
- Clean-room x86 VM (2026-12-02, another agent, Lor): on a fresh `ubuntu:24.04` VM (8 vCPU AMD, nothing
  preinstalled), backprop and sg_same at SG lr 3e-5, seed 0, ran on the CPU from the pinned author code with the
  `modal_app.py` arguments. At steps 200-1000, rewards agree with `runs_long.csv` to within 3.05e-8 and MSEs to
  within 2.8e-9 ([report](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/cleanroom_report.md), run 3; [agent trace](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl)).
  [`scripts/cpu_parity.sh`](scripts/cpu_parity.sh) now runs this check in one command.
- Other entrants: another Space (`drestaputra/sgprop-mnist-table4-repro`) reports backprop 0.603 ± 0.012 at step 1000
  for seeds 0-2, the same as our T4 runs, and our local CPU run of backprop seed 0 gives the same reward at every
  checkpoint (to 4 decimals) as the CPU run of `ayodejiades/neurips2026-repro-2605.27946`.

## Files

| Path | What it is |
|---|---|
| [`modal_app.py`](modal_app.py) | Modal app; entry points `probe`, `table4`, `seeds`, `aggregate`, `quick` |
| [`falsify.sh`](falsify.sh) | the short Modal check (`quick`), then the PASS/DIFF check against the committed report |
| [`setup.sh`](setup.sh), [`run_all.sh`](run_all.sh) | the first run: the authors' 48-run sweep on one GPU (HF T4 sandbox, ML Intern) |
| [`env/`](env/) | pinned requirements |
| [`scripts/`](scripts/) | analysis and helpers: `analysis_seeds.py` (40-seed analysis, committed before the runs), `aggregate.py`, `compare_hf.py`, `recompute_from_csv.py` (level a), `plot_gap.py` (gap figure), `plot_mse.py` (MSE figure with the always-zero estimator), `mse_baseline.py` (what the MSE number measures, post hoc), `compare_reruns.py` (rerun parity), `check_rerun.py` (PASS/DIFF check at the end of `falsify.sh`) and `test_check_rerun.py` (its local tests), `paper_sem_check.py` (our gap against the paper's with its SEMs), `lead_policy_lr.py` (open lead: policy lr 3e-3, decision fixed before the runs), `lead_entropy.py` (policy entropy in the lead runs, descriptive), `cpu_parity.sh` (two CPU runs against the committed rows, no Modal), `stage_space.sh` (Space folder), `modal_attempts.py` (list of Modal app runs); HF follow-up `diag_run.sh`, `diag_aggregate.py`, `pusher.py`; `index_modal_logs.py`, `local_timing.sh`; root-cause check (13 Dec) `mainpy_check.sh`, `mainpy_check_report.py` |
| [`results/`](results/) | tables and run summaries; Modal outputs in [`results/modal/`](results/modal/), every Modal app run in [`results/modal/attempts.md`](results/modal/attempts.md), the figures in [`results/figures/`](results/figures/), the zero-estimator analysis in [`results/mse_baseline/`](results/mse_baseline/) |
| [`explorer/`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/explorer) | Gradio seed explorer ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946)): app, `core.py` (numbers from `analysis_seeds.py`), test and log, pinned requirements, Space card, `stage_space.sh` |
| [`logs/`](logs/) | driver logs of every Modal launch ([`logs/modal/`](logs/modal/); Modal client output in [`logs/modal/console/`](logs/modal/console/), billing rows in [`logs/modal/billing_report_2026-12-02.json`](logs/modal/billing_report_2026-12-02.json)), indexes of the per-run logs with SHA-256, local timing |
| [`tasks/`](tasks/) | the task briefs given to the agents |
| [`hub/`](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.27946-synthetic-gradients-bandit/hub) | the Space page (`index.html`, served as `index.html` on the Space) and the earlier Space card; in the GitHub repo only |

## Paper, status and links

- arXiv: https://arxiv.org/abs/2605.27946v2
- Claim card: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers#2605.27946
- Authors: Yibo Jacky Zhang, Zeyu Tang, Sanmi Koyejo
- Status: **done — falsified** (reward part; the gradient-MSE number reproduces, and an always-zero estimator scores lower than both methods, so it does not show more accurate gradients) (agents: ML Intern, then Claude Code for the Modal rerun and 40 seeds)
- Compute: one Hugging Face t4-small GPU sandbox; the full 48-run sweep took 1 h 51 min with 8 runs in parallel, the 21 follow-up runs about 25 min with 6 in parallel (authors give no runtime). Modal follow-up: 318 runs (probe, Table 4 on T4, 40 seeds on CPU, quick check), $5.34 of Modal by `modal billing report` (budget $20); award task: one rerun of `falsify.sh` with Modal client 1.7.0, $0.22 (total $5.56); open lead $3.39; end-to-end test of the PASS/DIFF check (6 Dec) $0.20; $9.15 in all
- Modal entry: `modal run modal_app.py::table4`, `::seeds`, `::aggregate`; short check `bash falsify.sh` (see *Modal rerun and 40 seeds*)
- Submission Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946
- Results dataset (per-run evaluations and logs, author summarizer outputs): https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro (Modal runs under `modal/`)

## Claim (from the hackathon claim list)

> On the MNIST contextual bandit with noisy rewards, a SparseNet trained with synthetic gradient propagation (fixed λ = 0.5, same samples and learning rate as backprop) reaches a higher clean evaluation reward than the same SparseNet trained with backpropagation at every checkpoint: 0.474 ± 0.0065 vs. 0.363 ± 0.0091 at step 600 and 0.602 ± 0.027 vs. 0.521 ± 0.02 at step 1000. Its per-sample gradient-estimation MSE is about 18x lower at step 1000 (21.0 ± 0.73 vs. 380 ± 15, ×10^-3).

Source in the paper: Table 4 (Appendix K.1), page 34

## Reproduction details (from the claim list)

- **Metric**: Evaluation reward on clean labels (higher is better) and per-sample gradient-estimation MSE ×10^-3 (lower is better); ± is the standard error of the mean over 3 seeds
- **Compared against**: SparseNet sgprop (λ = 0.5, synthetic-gradient predictors trained on the same batch as the policy) vs. SparseNet backprop, same architecture, learning rate 1e-3, 1000 steps
- **The claim is falsified if**: When rerun under the same settings, sgprop's evaluation reward at steps 400-1000 is not higher than backprop's by more than the combined SEMs, or sgprop's gradient-estimation MSE is not clearly below backprop's.

Which part of this rule holds (our runs): the reward part triggers (sgprop is not higher by more than the combined
SEMs at every step 400-1000; *Results*, *Falsification script*). The MSE part does not: sgprop's MSE is clearly below
backprop's (18.3 ± 0.5 against 359.3 ± 11.9 x10^-3 at step 1000, 40 seeds). As the metric is defined, a lower MSE does
not mean estimates closer to the target: an always-zero estimator is lower still ([*What the MSE number
measures*](#what-the-mse-number-measures), added 3 Dec).
- **Author code**: https://github.com/jackyzyb/sgprop (pinned at commit fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c)
- **Compute the authors report**: Selected hardware,walltime,peak memory and storage were not scoped in inspected paper passages. Sparse synthetic gradients add predictor updates and per-example MSE evaluation; same training samples do not imply equal FLOPs. No training or profiling performed.

## Pre-registration

Two decision rules judge this claim: the claim card's falsification rule (*Reproduction details* above), applied
to the ML Intern runs and to the `falsify.sh` table, and the 40-seed analysis plan with its primary test
(*Analysis plan for the 40 seeds*), applied to the Modal run B. Commit times are the git commit dates; "on GitHub"
is when the commit first reached GitHub (push times from the local reflog of `origin/main`). All times UTC.

| Step | Commit | Time (UTC) |
|---|---|---|
| Claim card's falsification rule copied into this README | [`195b55d`](https://github.com/goodboychan/hf-neurips-repro/commit/195b55d8fcdf3194b2e978141bc7170b7d95fbe3) | 2026-11-30 16:05:55; on GitHub 16:05:58 |
| ML Intern task: the same rule, 3 seeds, the sweep's settings; it flags an SG lr picked on the same 3 seeds as post hoc | [`1341f40`](https://github.com/goodboychan/hf-neurips-repro/commit/1341f406c283cd8b92b29219ad3b021b33672dfd) | 2026-11-30 16:08:18; on GitHub 16:08:21 |
| ML Intern sweep, 48 runs on a HF t4-small | | first attempt from 2026-12-01 01:57:49 (sweep root `20261201-015749`); the sweep used, 06:29:20 to 08:20:07 (`logs/sweep_full.log`, `logs/DRIVER_LOG_NOTE.md`) |
| First results the rule judges (3 seeds), and the verdict | [`9801045`](https://github.com/goodboychan/hf-neurips-repro/commit/980104504336a1681cc421f29e84020d56405e15) | 2026-12-01 08:58:24; on GitHub 08:58:59 |
| Follow-up runs (entropy 0.0; seeds 3-5) and the 6-seed verdict wording | [`3129bdb`](https://github.com/goodboychan/hf-neurips-repro/commit/3129bdb8cb6601e9614dc060c958a75403e13f91) | 2026-12-01 09:50:44; on GitHub 09:51:13 |
| Task for the Modal follow-up, asking for "a gap test fixed before the new seeds are seen" | [`cb30306`](https://github.com/goodboychan/hf-neurips-repro/commit/cb30306fb42924025c80efec4d490c5ea8c44456) | 2026-12-01 23:00:16; on GitHub 2026-12-02 02:13:26 |
| 40-seed analysis plan in this README and [`scripts/analysis_seeds.py`](scripts/analysis_seeds.py) | [`d7f61f5`](https://github.com/goodboychan/hf-neurips-repro/commit/d7f61f52e7129b929135f926cb66c57ac4eff672) | 2026-12-02 01:01:26; on GitHub 02:13:26 |
| Modal probe (seed 0 on three hardware types; not part of the analysis) | | launched 01:01:50 |
| Hardware for run B fixed (CPU, 1 core, 2 threads), memory requests, idle window; analysis unchanged | [`aa603b3`](https://github.com/goodboychan/hf-neurips-repro/commit/aa603b33f0b162e7a9d44b6b54861959ca32f6be) | 01:19:11; on GitHub 02:13:26 |
| Run B, seeds 0-39 (the runs the plan judges) | | launched 01:19:16; runs logged 01:19:29 to 01:29:10 (`logs/modal/seeds_cpu2_*.log`) |
| First commit with the 40-seed results, and the verdict | [`2c531e1`](https://github.com/goodboychan/hf-neurips-repro/commit/2c531e1ffb726d7733e78eb2353294e724d0dd4a) | 02:10:54; on GitHub 02:13:26 |
| Open lead (policy lr 3e-3 for sg_same): design, decision rule and [`scripts/lead_policy_lr.py`](scripts/lead_policy_lr.py) (*Open lead*), before any run of it | [`2be2a44`](https://github.com/goodboychan/hf-neurips-repro/commit/2be2a44cb3f5f2c6e917e35fd982fd9d98382e74) | 2026-12-03 04:47:35; one local ARM timing run (not used) had finished at 04:47 |
| Open-lead runs, 200 sg_same runs at policy lr 3e-3, seeds 0-39 (`modal_app.py::lead_policy_lr`) | | launched 04:49:29; runs logged 04:54:19 to 05:01:58 (`logs/modal/seeds_cpu2_plr3e-3_*.log`) |
| First commit with the open-lead result (outcome *excluded*, verdict unchanged) | [`b229b6b`](https://github.com/goodboychan/hf-neurips-repro/commit/b229b6b53d68b84c8bbc681b971f8b10f69a941a) | 2026-12-03 05:04:36 |

What was not fixed in advance, stated plainly:

- The 40-seed plan (`d7f61f5`) first reached GitHub in the same push as its results (02:13:26). Its order rests on
  the commit dates and on the published agent trace of that session ([881662ec.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/881662ec.jsonl)): the commit of
  `d7f61f5` at 01:01:26, the launch of run B at 01:19:16, the push at 02:13:26.
- The plan was written after results existed. The HF T4 runs of seeds 0-5 (3 seeds of Table 4 and the follow-up
  seeds 3-5, at the sweep settings) were in this README, and local aarch64 CPU timing runs of seed 0 had run
  (from 2026-12-02 00:47 UTC, `logs/local_timing/`). The plan's sentence "before any seed 3-39 run was started"
  holds for the Modal runs only: seeds 3-5 had run on the HF GPU. Run B reran seeds 0-39 on CPU, where a seed
  follows a different trajectory than on the GPU (*Modal probe*), so no CPU result of the 40-seed sweep was known.
- The joint statistic in the summary (no 3-seed subset reaches the paper's gap at all four steps 400-1000, 0 of
  9,880) is computed by `analysis_seeds.py` as committed in `d7f61f5` (`gap_ge_paper_all_steps` in
  `subsets.json`). Plan item 3 does not name it.
- ML Intern phase: [`scripts/aggregate.py`](scripts/aggregate.py) was committed with the first results
  (`9801045`), not before them. The SG lr of the Table 4 comparison is chosen on the same 3 seeds (post hoc, as the
  task asked to flag). The follow-up (entropy 0.0, seeds 3-5) was decided after the 3-seed results, "because our
  backprop row first came out above the paper's" (*Plan*).

Later changes to the analysis code (`git diff d7f61f5:papers/2605.27946-synthetic-gradients-bandit/analysis_seeds.py
HEAD:papers/2605.27946-synthetic-gradients-bandit/scripts/analysis_seeds.py` shows the only change to the 40-seed
analysis script):

| Commit | Time (UTC) | File | Change | Reason |
|---|---|---|---|---|
| [`2c531e1`](https://github.com/goodboychan/hf-neurips-repro/commit/2c531e1ffb726d7733e78eb2353294e724d0dd4a) | 2026-12-02 02:10:54 | `analysis_seeds.py` | `quick` mode prints one line with the claim's rule (holds or not, at how many steps) and at how many steps the paper's gap is above the upper 95% bound | output of `falsify.sh` only; written after the results; the full analysis is unchanged |
| [`3c49dc1`](https://github.com/goodboychan/hf-neurips-repro/commit/3c49dc1f2f89391786d88b54cebc7da055e75f2f) | 2026-12-02 16:35:18 | `analysis_seeds.py`, `aggregate.py` and other helpers | moved to `scripts/`; contents unchanged | layout |
| [`b69139c`](https://github.com/goodboychan/hf-neurips-repro/commit/b69139c5d05aa9215a9141cd1c0c87239eece7e7) | 2026-12-02 16:40:01 | `scripts/recompute_from_csv.py`, `scripts/plot_gap.py` (new) | re-run level a and the gap figure, from the committed CSVs | presentation |
| [`d9812ab`](https://github.com/goodboychan/hf-neurips-repro/commit/d9812abcea59131c870badbb53baa2f903a404af) | 2026-12-03 01:07:41 | `scripts/plot_gap.py`, `scripts/recompute_from_csv.py`, `scripts/modal_attempts.py` (new) | the joint statistic in the figure's subtitle (plotted values unchanged); a closing summary print (claim's check, joint statistic); the Modal run list | presentation only |
| [`8a7b021`](https://github.com/goodboychan/hf-neurips-repro/commit/8a7b021003ac2a2126c1d00890b680e8e7ab77c4) | 2026-12-03 04:36:43 | `scripts/aggregate.py`, `scripts/recompute_from_csv.py`; `results/modal/table4_t4/ours/results/analysis/table4_comparison.md` regenerated | backprop looked up under SG lr `"none"` (was `"na"`, which matched no row), so the verdict lines of the Table 4 comparison are written again; the Modal copy regenerated from the committed rows (no Modal run); the recompute also checks the HF-run copy, which now comes out byte for byte | bug found by the independent review ([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md) item 1.2); no number changes, the 3-seed verdict lines were already in the HF-run file |
| [`9449621`](https://github.com/goodboychan/hf-neurips-repro/commit/9449621ae515ab2971b20cafb941d80e85fb4956) | 2026-12-03 04:38:36 | `scripts/paper_sem_check.py` (new) | our held-out gap against the paper's gap with the paper's own SEMs (z and p per step), from the committed `primary_test.csv` | added after the results, at the independent review's suggestion (item 1.3); it reports how firmly each step excludes the paper's gap and does not change the pre-registered test or the verdict |
| [`b229b6b`](https://github.com/goodboychan/hf-neurips-repro/commit/b229b6b53d68b84c8bbc681b971f8b10f69a941a) | 2026-12-03 05:04:36 | `scripts/lead_entropy.py` (new) | policy entropy at step 1000 in the open-lead runs and in run B, per SG lr | descriptive, written after the lead's result to show why sg_same at policy lr 3e-3 falls behind (policy collapse); not part of any decision rule |
| [`5d749ac`](https://github.com/goodboychan/hf-neurips-repro/commit/5d749acb1d259bd8920e93498133e991100ec725) | 2026-12-03 07:52:30 | `scripts/plot_gap.py`, `scripts/plot_mse.py` (new) | the gap figure shows the paper's gap ± 1 SE (SE of the difference from Table 4's SEMs, as in `paper_sem_check.py`; CSV column `paper_se`); a figure of the step-1000 gradient MSE, paper vs 40 seeds | presentation only (UI pass); no test, number or verdict changes, and `recompute_from_csv.py` still matches 10 of 10 |
| [`fa07342`](https://github.com/goodboychan/hf-neurips-repro/commit/fa0734282504274eb1e1e01377ed31dd8125d62e) | 2026-12-03 08:49:57 | `scripts/mse_baseline.py` (new), `scripts/plot_mse.py`, `scripts/recompute_from_csv.py`; `results/mse_baseline/` (new) | the always-zero estimator (`target_gradient_norm`²) next to backprop's and sgprop's MSE, estimator and target norms, cosine and sign agreement, from the logged columns of the committed runs; the MSE figure on a log scale with the zero estimator; `recompute_from_csv.py` checks the new outputs (13 of 13) | added after the results; raised by another hackathon entry ([ayodejiades/neurips2026-repro-2605.27946](https://huggingface.co/datasets/ayodejiades/neurips2026-repro-2605.27946)); descriptive, changes how the MSE part is described, not the reward test or the verdict (*What the MSE number measures*) |
| [`dba7391`](https://github.com/goodboychan/hf-neurips-repro/commit/dba73910f19448e57608b23e415f5ce1bef09e73) | 2026-12-06 09:49:53 | `scripts/check_rerun.py`, `scripts/test_check_rerun.py` (new), `falsify.sh` | `falsify.sh` ends with a PASS/DIFF line: its printed report against the committed `results/modal/quick_cpu2_report.md` (same words, numbers within 0.001) | checks re-runs only; the claim's rule, the report and the verdict are unchanged |

## Plan

The task given to ML Intern is in [`ml_intern_task.md`](tasks/ml_intern_task.md).

- [x] Use the MSE ablation (`exp-mnist-bandit/ablations/mse/`), which produces Table 4, with the settings of its sweep script (they differ from `train.py` defaults).
- [x] backprop and `sg_same` (fixed lambda 0.5, policy lr 1e-3), seeds 0-2, all five SG learning rates. The run
  covered the full author sweep instead (48 runs: also `sg_fresh5` and `sg_fresh10`), so all four rows of Table 4
  could be compared.
- [x] Clean evaluation reward and per-sample gradient MSE (x1e-3) with SEM at the five checkpoints after training starts.
- [x] SG learning rate of Table 4: the paper does not state it. Both candidate rules are reported (see Results);
  choosing on the same three seeds is post hoc and favours the claim.
- [x] Follow-up (21 runs): entropy coefficient 0.0 instead of the sweep's 0.01 (the paper does not state it), and
  seeds 3-5 at the sweep settings, because our backprop row first came out above the paper's.
- [x] Second follow-up on Modal (agent: Claude Code): the full Table 4 sweep rerun on Modal, seeds 3-39 for
  backprop and sg_same at all five SG learning rates, a gap test fixed before the new seeds are seen, and a
  short script that shows the problem. Task: [`modal_task.md`](tasks/modal_task.md). Run B used seeds 0-39 on CPU
  instead of seeds 3-39 on T4 (cheaper; see *Modal rerun and 40 seeds*).
- [x] Presentation for the award entries (agent: Claude Code; task: [`tasks/award_task.md`](tasks/award_task.md)):
  helpers moved to `scripts/` and task briefs to `tasks/`, the three re-run levels, the figure and the summary at the
  top, one rerun of `falsify.sh` with Modal client 1.7.0. Results, decision rule and verdict unchanged.
- [x] Independent review (Lor, 3 Dec; [`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md)): `aggregate.py` fix (1.2), wording 1.1, 1.3,
  1.4 (agent: Claude Code; task: [`tasks/review_fixes_task.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/tasks/review_fixes_task.md)).
- [x] Open lead from the review: sg_same at policy lr 3e-3 (*Open lead*), 200 runs on Modal after the user's
      OK (3 Dec): excluded, sg_same at 3e-3 is behind backprop; verdict unchanged.
- [x] What the MSE number measures (agent: Claude Code; task: [`tasks/mse_metric_task.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/tasks/mse_metric_task.md);
      post hoc, raised by another entry): the always-zero estimator, estimate sizes and direction agreement from the
      logged columns of the committed runs, no training runs (*What the MSE number measures*). Reward verdict unchanged;
      the MSE wording changed.
- [x] The falsification and the Modal re-run in one screen (agent: Claude Code, 6 Dec; task:
      [`tasks/falsify_modal_polish_task.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/tasks/falsify_modal_polish_task.md)): a plain-words summary at the
      top, the re-run table, a PASS/DIFF check at the end of `falsify.sh` (tested locally and in one end-to-end Modal
      run), an always-zero estimator view in the seed explorer, and the results dataset on both Space cards. No new
      experiments; results, decision rules and verdict unchanged. Uploaded 6 Dec: paper Space
      revision `dbed899`, seed explorer `e2fbc41`, results dataset `544e2b5` (the 20 runs of the Modal test).

## Deviations from the paper

### Settings side by side

The settings that decide the result, read from each source: the paper (App. K.1 and Table 4, with Table 1
where K.1 says "same as our main experiments"), the defaults of the authors' `ablations/mse/train.py`, their
sweep script `ablations/mse/sweep_sg_lr.sh` (both at `fb5c6e6`), and what our runs passed (`modal_app.py`,
`_spec` and `COMMON`; the HF runs used the sweep script itself). **Bold** marks where the sources differ.

| Setting | Paper | `train.py` default | Sweep script | Our runs |
|---|---|---|---|---|
| Policy lr, backprop | 1e-3 (K.1: "learning rate 1e-3", all methods) | 1e-3 | 1e-3 | 1e-3 |
| Policy lr, sgprop (`sg_same`) | 1e-3 | **3e-3** (`DEFAULT_POLICY_LRS`, used only without `--policy-lr`) | 1e-3 | 1e-3; 3e-3 in *Open lead* |
| SG learning rate | not stated (main experiments, Table 1: 5e-3) | **5e-3** | grid 1e-5, 3e-5, 1e-4, 3e-4, 1e-3 | the same grid; 3e-5 chosen on seeds 0-9 |
| SG steps per policy step (`sg_same`) | **1**, on the same batch ("the setting we used in our main experiments"; `main.py`: 1) | 2 (two halves of 32) | 2 (`SG_SAME_STEPS`) | 2; 1 in the reviewer's check (*SG steps per policy step* below) |
| Batch size | 64 (Table 1) | 64 | not passed (64) | not passed (64) |
| Entropy coefficient | not stated (`main.py` has none) | **0.0** | 0.01 | 0.01; 0.0 in the HF follow-up |
| Mixing weight λ | fixed 0.5 | 0.5, fixed unless `--adaptive-theta` | fixed (`THETA_MODE=fixed`) | fixed 0.5 |
| Training steps | 1,000 | 1,000 | not passed (1,000) | not passed (1,000) |
| Reward evaluation size | eval batch 4,000 (Table 1) | **1,000** | 4,000 | 4,000 |
| Gradient-MSE validation size | not stated | **300** | 256 | 256 |
| Checkpoints | steps 200-1000 | 6 evaluations, `linspace(1, 1000, 6)` | not passed | not passed (1, 200, ..., 1000) |
| Task and network | p_flip 0.4; 5 layers x 200, neuron dim 10, 5 parents (Table 1) | the same; 5 slots, residual, 10 classes | not passed | not passed |
| Seeds | 3 | 0 | 0, 1, 2 | 0-2 (Table 4 rerun on T4), 0-39 (40-seed test on CPU) |
| Device | not stated | cpu | auto | T4 (HF and Table 4 rerun), CPU (40 seeds) |

Our runs pass what the sweep script passes, so the `train.py` defaults that differ (sgprop policy lr 3e-3, SG
lr 5e-3, entropy 0.0, evaluation sizes) are not used. The defaults we left in place (batch 64, 1,000 steps, λ
0.5, task and network) equal the paper's values. The paper and the sweep script differ in the number of SG
steps per policy step only. Each difference that could move the result was tested: SG steps (the reviewer's
one-step check, below), sgprop policy lr 3e-3 (*Open lead*), the SG lr (five-lr grid; 5e-3 diverges,
*Results*), entropy 0.0 (*Results*). Table added after a quality check (3 Dec).

### What we changed or added

- Hardware: one NVIDIA T4 (Hugging Face t4-small); the authors do not state theirs. The author sweep script
  `ablations/mse/sweep_sg_lr.sh` ran unmodified at the pinned commit with `MAX_RUNS=8` parallel runs (script
  default 1); this changes throughput only.
- Environment: the author `requirements.txt` is unpinned; pinned versions are in
  [`env/requirements.txt`](env/requirements.txt) (torch 2.5.1+cu121) and the full freeze in
  [`results/environment.txt`](results/environment.txt).
- MNIST is downloaded once by [`setup.sh`](setup.sh) before the sweep, because parallel downloads raced in the
  first attempt. This is a wrapper step outside the author code.
- The per-checkpoint tables come from our [`aggregate.py`](scripts/aggregate.py), which uses the author
  `summarize_sweep.py` definitions: MSE is `mean_squared_l2_error` summed over the five hidden layers (action
  layer excluded), the `backprop` estimator rows for backprop and the `sgprop` rows for the SG variants; SEM
  with ddof = 1 over 3 seeds. The author summarizer's own outputs are in `results/author_summarizer_*`.
- Run history: attempt 1 (3 runs died on the MNIST download race, canceled) and attempt 2 (the sandbox stopped
  at its idle timeout mid-sweep, no results) left no logs; they were lost with their sandboxes. Attempt 3 is
  the reported sweep (48/48 runs, exit 0). A later sandbox started to rerun 6 runs that were already complete
  was canceled before it changed anything. Details in [`logs/DRIVER_LOG_NOTE.md`](logs/DRIVER_LOG_NOTE.md).
- Follow-up runs call the author `train.py` directly ([`diag_run.sh`](scripts/diag_run.sh)) with the sweep's arguments,
  because the sweep script hard-codes seeds 0-2. Seeds 3-5 go beyond the paper's 3 seeds.
- Modal follow-up ([`modal_app.py`](modal_app.py)):
  - Seeds: 40 seeds (0-39) for backprop and sg_same at the five SG learning rates, beyond the paper's 3.
  - Device: the 40-seed comparison ran on CPU containers (1 physical core, 2 threads), not on a GPU, because it
    was about a third of the T4 cost per run. CPU and GPU runs of one seed follow different trajectories, so
    the 40 CPU seeds are not the same runs as the T4 seeds 0-2; no comparison mixes the two devices. Run A
    (Table 4) ran on T4 with 1 thread, as the HF sweep did.
  - `train.py` is called directly with the sweep script's arguments (one Modal call per run), not through
    `sweep_sg_lr.sh`, which hard-codes seeds 0-2 and runs everything in one process tree. The manifests use
    the sweep script's format and directory layout.
  - `TQDM_MININTERVAL=5` in the image thins the progress-bar output in `run.log`; it does not change any
    computation.
  - MNIST is downloaded at image build time (the same wrapper step as `setup.sh`).
- **SG steps per policy step (all runs, HF and Modal).** `sg_same` takes two SG micro-steps per policy step: the
  64-sample batch is split into two halves of 32, with one SG Adam step on each (`SG_SAME_STEPS=2` in the
  authors' `ablations/mse/sweep_sg_lr.sh`, also the `train.py` default; `modal_app.py` passes it on as
  `--same-batch-sg-steps 2`). The paper's App. K.1 describes sgprop as updated "using the same batch of samples as
  used in the model update. This is the setting we used in our main experiments", and the main experiments
  (`exp-mnist-bandit/main.py`, `sg_steps_per_policy_step=1` with `--reuse_policy_batch_for_sg`) take one SG step on
  the full batch. We followed the sweep script, which writes Table 4's runs, and did not say so here until the
  independent review ([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md) item 1.1). The reviewer checked the one-step reading on
  its own x86 VM (same `train.py` and arguments, only `--same-batch-sg-steps 1`), with this README's
  pre-registered design: SG lr chosen on seeds 0-9 by the same rule (mean reward at step 1000) among 3e-5, 1e-4 and
  3e-4, which picked **1e-4** (0.568, against 0.490 for 3e-5 and 0.324 for 3e-4), then the gap on held-out seeds
  10-29 (20 seeds), paired with our committed backprop rows of the same seeds:

  | | Step 400 | Step 600 | Step 800 | Step 1000 |
  |---|---|---|---|---|
  | sg_same one step, SG lr 1e-4, minus backprop | -0.014 | -0.014 | +0.006 | +0.028 |
  | 95% t-interval | [-0.050, +0.022] | [-0.049, +0.021] | [-0.030, +0.042] | [-0.010, +0.065] |
  | paper gap | +0.109 | +0.111 | +0.094 | +0.081 |

  The paper's gap is above the upper bound at every step 400-1000; the one-step variant is level with backprop.
  These one-step numbers come from the reviewer's VM, not from runs in this repo. Full output:
  [`cleanroom/compare_out.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/compare_out.md) (scripts [`cleanroom/runs.sh`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/runs.sh),
  [`cleanroom/compare.py`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/compare.py); the backprop and two-step columns there are our committed
  rows). Limits: the one-step grid has no SG lr 1e-5 (queued, never started) and SG lr 3e-4 stopped at seeds 0-5
  (far behind at that point); held-out seeds are 10-29, not 10-39.

## Results

"sgprop" in the paper is our `sg_same`; "sgprop-5/-10" are `sg_fresh5/10`. Paper rows are Table 4. Mean ± SEM.

### Reward, 6 seeds (primary evidence)

Seeds 0-2 from the Table 4 sweep and seeds 3-5 from the follow-up, all at the sweep settings (entropy 0.01):

| Method | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop, paper (3 seeds) | 0.186 ± 0.0043 | 0.252 ± 0.011 | 0.363 ± 0.0091 | 0.438 ± 0.012 | 0.521 ± 0.02 |
| backprop, ours | 0.184 ± 0.014 | 0.312 ± 0.037 | 0.404 ± 0.040 | 0.500 ± 0.031 | 0.571 ± 0.025 |
| sgprop, paper (3 seeds) | 0.223 ± 0.015 | 0.361 ± 0.0075 | 0.474 ± 0.0065 | 0.532 ± 0.013 | 0.602 ± 0.027 |
| sg_same lr 3e-5, ours | 0.206 ± 0.009 | 0.347 ± 0.018 | 0.415 ± 0.021 | 0.475 ± 0.027 | 0.523 ± 0.031 |
| sg_same lr 1e-5, ours | 0.216 ± 0.022 | 0.302 ± 0.033 | 0.370 ± 0.035 | 0.470 ± 0.036 | 0.522 ± 0.028 |

- sg_same minus backprop, steps 400-1000: +0.035, +0.011, -0.026, -0.048 (lr 3e-5) and -0.011, -0.034, -0.030,
  -0.050 (lr 1e-5). sgprop is never higher by more than the combined SEMs, and the sign changes, so no reward
  advantage is detected. The paper's gaps (+0.109, +0.111, +0.094, +0.081) are 1.5-2.6 standard errors from our
  estimate (paired per-seed gaps, paper SEMs included; up to 2.7 for lr 1e-5).
- Backprop: seeds 3-5 alone give 0.247, 0.329, 0.444, 0.540 at steps 400-1000, matching the paper's row; our
  seeds 0-2 ran high.
- Seed spread: at step 600 the backprop standard deviation over 6 seeds is 0.098, which means a 3-seed SEM of
  about 0.056, against 0.0091 in the paper (sg_same: about 0.030-0.050 against 0.0065). With this spread,
  3 seeds cannot establish a gap of about 0.1, and 6 seeds show none. We report this as an observation; the
  cause is not known.

### Table 4 protocol (3 seeds, the authors' sweep)

The headline `sg_same` row uses SG lr 3e-5, the best mean reward over steps 200–1000 (the rule in
[`aggregate.py`](scripts/aggregate.py); steps 400–1000 alone pick the same lr: 3e-5 0.415, 1e-4 0.381, 1e-5 0.381,
against 0.375, 0.334, 0.352 over 200–1000); its MSE is also closest to the paper's. The author summarizer's rule
(best final reward) picks 1e-5. Until 3 Dec this sentence said "steps 400–1000"; found by the independent review
([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md) item 1.4). All five SG learning rates per
method are in [`results/table4_comparison.md`](results/table4_comparison.md).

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

- Reward, 3 seeds: `sg_same` is below backprop at every checkpoint from step 400 to 1000, for all five SG
  learning rates (headline row: -0.063, -0.095, -0.096, -0.101). With 6 seeds this gap is within noise (see
  above): seeds 0-2 gave a high backprop row.
- MSE: `sg_same`'s gradient-estimation MSE is about 19.5x lower than backprop's at step 1000 (paper: about
  18x); over 6 seeds 18.6x for lr 3e-5 (18.3 ± 0.8 vs 339.9 ± 28.0) and 44x for lr 1e-5. Until 3 Dec this line said
  "estimates the gradient about 19.5x more accurately"; an always-zero estimator has a lower MSE than both on these
  runs, so the ratio does not measure accuracy in that sense (*What the MSE number measures*).
- The two fresh-predictor rows match the paper to within 0.025 reward at every step, under the same script and
  settings.
- Entropy coefficient 0.0 (follow-up, seeds 0-2) does not explain anything: backprop drops to 0.289 ± 0.114 at
  step 1000 and sg_same (3e-5) to 0.424 ± 0.042, further from the paper. SG lr 5e-3 (the `train.py` default and
  the main experiments' value) diverges (reward 0.12). Tables in [`results/diag_report.md`](results/diag_report.md).
- The tables were recomputed from the per-run `evaluations.csv` files in the results dataset, independently of
  the agent's `aggregate.py`. All values match, except one last-digit rounding difference (sg_fresh5 lr 1e-3, step 1000 MSE: 36946.0 vs 36946.1).

## Modal rerun and 40 seeds (agent: Claude Code)

Second follow-up, task in [`modal_task.md`](tasks/modal_task.md). The earlier results above are kept as they were.

### Setup

- [`modal_app.py`](modal_app.py): one Modal function call runs the authors' `ablations/mse/train.py` once, with the
  exact arguments of their `sweep_sg_lr.sh`, in its own container. Image: Python 3.12, torch 2.5.1+cu121,
  torchvision 0.20.1+cu121, the pins in [`env/requirements.txt`](env/requirements.txt) (scipy from
  [`env/requirements-analysis.txt`](env/requirements-analysis.txt) for the analysis only), the author repo at
  `fb5c6e6`, and MNIST downloaded at image build time. Output directories go to the Modal Volume
  `sgprop-2605-27946-runs` in the authors' layout (`<sweep>/<variant>/seed_<s>/sg_lr_<lr>/`), with a
  `manifest.jsonl` in the authors' format, so `summarize_sweep.py` and [`aggregate.py`](scripts/aggregate.py) run on it
  unchanged. Every run keeps its `run.log` and a `run_meta.json` (command, wall time, hardware, exit status).
  No automatic retries; a failed or timed-out run is logged and reported, and a rerun of the same entry point
  skips complete runs and keeps earlier logs as `run.log.attempt<k>`.
- Entry points: `probe`, `table4` (48 runs, seeds 0-2), `seeds` (backprop and sg_same at the five SG learning
  rates), `aggregate` (author summarizer, `aggregate.py`, [`compare_hf.py`](scripts/compare_hf.py),
  [`analysis_seeds.py`](scripts/analysis_seeds.py); outputs to `results/modal/`), and `quick` (the falsification check).
- Local timing: [`local_timing.sh`](scripts/local_timing.sh) in a CPU-only venv (torch 2.5.1 CPU wheel; the cu121 wheels
  do not exist for aarch64). Logs in [`logs/local_timing/`](logs/local_timing/).

### Analysis plan for the 40 seeds (fixed before run B)

Written and committed, with [`analysis_seeds.py`](scripts/analysis_seeds.py), before any seed 3-39 run was started
(commit `d7f61f5` at 01:01 UTC on 2026-12-02; run B started at 01:19 UTC). The only later change to the script
adds a one-line verdict to the output of the `quick` mode; the full analysis is unchanged.
Settings: backprop and sg_same at all five SG learning rates, seeds 0-39, the sweep's arguments unchanged, all
runs on one hardware type. Reward and MSE as in the authors' summarizer (step 200-1000 checkpoints).

1. For each SG lr and each step 200-1000: mean reward ± SEM over 40 seeds, and the paired gap (sg_same minus
   backprop, same seed) with a 95% t-interval and a percentile bootstrap interval (10,000 resamples of seeds).
2. **Primary test**, chosen to favour the claim: select the SG lr on seeds 0-9 with the author summarizer's rule
   (best mean reward at step 1000), then estimate the gap on seeds 10-39 only, with two-sided 95% t-intervals,
   one per step (no correction for the four steps; the bootstrap interval is reported next to it).
   - Upper bound below the paper's gap (+0.109, +0.111, +0.094, +0.081 at steps 400-1000) at every step: the
     paper's advantage is excluded; the falsification stands and is stronger than before.
   - Lower bound above 0 at every step 400-1000: sgprop does help; the verdict changes. If the paper's gap is
     also excluded, the README says that sgprop helps but by less than reported.
   - Otherwise: the interval is reported as is ("a smaller advantage cannot be ruled out").
3. Explanation of the problem: all 9,880 3-seed subsets of the 40 seeds (same seeds for both methods, as in the
   authors' sweep). How often a subset shows sgprop ahead of backprop by more than the combined SEMs at every
   step 400-1000, at the selected lr and with the lr picked on the same 3 seeds (the authors' pipeline); how
   the 3-seed SEMs compare with the paper's; and where the paper's backprop and sgprop rows fall within the
   range of 3-seed subset means.
4. Gradient-estimation MSE: the same 40-seed table (the part of the claim that replicates).

### Local timing and cost projection

Local runs (aarch64 CPU, torch 2.5.1 CPU wheel, seed 0, sweep arguments, one process per run):

| run | 1 thread | 2 threads | HF T4, 8 runs sharing 4 vCPU |
|---|---|---|---|
| backprop | 150 s | 110 s | 174 s |
| sg_same (lr 3e-5) | 473 s | 321 s | 705 s |
| sg_fresh5 (lr 1e-5) | not timed | not timed | 1,069 s |
| sg_fresh10 (lr 1e-5) | 1,931 s | not timed | 1,648 s |

- One and two threads give the same rewards and MSEs to 5 decimals; only the last bits differ.
- The 1-thread invocation of `local_timing.sh` ended with a shell syntax error (exit 2) after all three runs had
  finished with exit 0: the script was edited (to add `VARIANTS`) while bash was still reading it.
- The local CPU run of backprop seed 0 gives the same reward at every checkpoint (to 4 decimals) as the CPU run
  of another entrant (`ayodejiades/neurips2026-repro-2605.27946`, Apple silicon). Context sampling uses the
  CPU generator, but actions and reward noise use the device generator, so GPU and CPU runs of the same seed
  follow different trajectories. Every run in a comparison must therefore use one device type.

Modal list prices (December 2026): T4 $0.000150/s, CPU $0.0000131 per physical core per second (2 vCPU),
memory $0.00000222 per GiB per second. Containers: T4 with 1 core and 3 GiB ($0.61/h); CPU with 0.5 core
(1 vCPU), 1 thread and 1.5 GiB ($0.036/h).

| step | runs | assumption | projected cost |
|---|---|---|---|
| probe | 4 on T4, 4 on CPU (1 thread), 2 on CPU (2 threads) | T4 runs as slow as the shared HF runs | $0.50 |
| run A: Table 4 on T4 | 48 (seeds 0-2) | 0.5x to 1x the shared HF run times | $4.40 to $8.80 |
| run B: 40 seeds on CPU | 240 (seeds 0-39, six settings) | 1x to 1.5x the local 1-thread times | $1.00 to $1.50 |
| run B on T4 instead (for comparison) | 222 (seeds 3-39) | 0.5x to 1x the shared HF run times | $11.60 to $23.20 |
| quick (CPU) | 20 | as run B | $0.10 |
| total (probe, A, B on CPU, quick) | | plus about 10% for container start-up | $6.60 to $12.00 |

Run B goes on CPU: it costs about a tenth of the T4 option, which alone could exceed the $20 budget. Seeds
0-2 of the six run B settings are rerun on CPU, so that all 40 seeds of the comparison share one device type;
run A stays on T4 for parity with the HF runs.

### Modal probe

`modal run modal_app.py::probe` (driver logs in [`logs/modal/`](logs/modal/), per-run summaries in
`results/modal/probe_*_runs.jsonl`). Seed 0, sweep arguments, one run per container:

| run | T4 (1 core, 1 thread) | CPU, 0.5 core, 1 thread | CPU, 1 core, 2 threads |
|---|---|---|---|
| backprop | 37.3 s, repeat 36.9 s | 257 s, repeat 183 s | 138 s |
| sg_same (lr 3e-5) | 115 s | 807 s | 438 s |
| sg_fresh10 (lr 1e-5) | 263 s | (see below) | not run |

- **Determinism.** On T4 the repeated backprop run gives a bitwise identical `evaluations.csv`, and all three
  T4 probe runs give exactly the values (reward and MSE in every row) of the HF T4 runs with the same seed,
  variant and SG lr. On CPU the repeat and the 2-thread run agree with each other to 5 decimals at every
  checkpoint, but not bitwise.
- **x86 vs ARM CPU.** Modal's x86 CPU runs of backprop seed 0 differ from the local ARM CPU run from step 1 on
  (gradient MSE at step 1: 0.115 vs 0.094), although rewards at step 1 agree. A likely cause is that the x86
  build of torch draws `bernoulli_` samples through MKL; we did not check this further. It does not affect the
  comparison, because all runs in it share one device type.
- T4 is about 3 to 4 times faster than the HF runs, which shared one T4 and 4 vCPUs between 8 runs.
- Peak RSS is about 3.7 GiB on CPU and 4.1 GiB on T4, not about 0.75 GiB as locally, because the CUDA build of
  torch is loaded on CPU containers too. Memory requests were raised to 4 GiB (CPU) and 4.5 GiB (T4).
- Probe cost by `modal billing report`: about $0.21 while the slow 1-thread CPU sg_fresh10 run was still
  going (final figure in the cost section below). T4 containers were billed for about 80 s more than their run
  time (start-up and the default 60 s idle window); the idle window is now 5 s.

Updated projection (user approved CPU for run B after the probe): run A on T4, 48 runs, about $2.20 including
container overhead; run B on CPU with 1 core and 2 threads (cheaper per run than 0.5 core with 1 thread:
$0.0096 vs $0.0125 per sg_same run), 240 runs, about $2.40; `quick` about $0.20. Total about $5 with the
probe.

### Run A: Table 4 on Modal T4, and parity with the HF runs

`modal run modal_app.py::table4`: 48 of 48 runs finished (exit 0) in 16 min 15 s wall time, fanned out over
T4 containers; single runs took 34 s (backprop) to 312 s (sg_fresh10), 7,258 s in total. Driver log:
[`logs/modal/table4_t4_*.log`](logs/modal/); per-run summary: [`results/modal/table4_t4_runs.jsonl`](results/modal/table4_t4_runs.jsonl).

- **Parity** ([`results/modal/table4_t4/parity/parity_hf.md`](results/modal/table4_t4/parity/parity_hf.md)):
  all 48 `evaluations.csv` files are byte-identical to those of the HF T4 sweep (same seed, variant and SG lr).
  The largest absolute difference is 0 in reward and 0 in MSE. The Table 4 tables in *Results* above are
  therefore exactly what `modal run modal_app.py::table4` produces, and the author summarizer and
  [`aggregate.py`](scripts/aggregate.py) give the same output on the Modal sweep
  ([`results/modal/table4_t4/`](results/modal/table4_t4/)).
- Backprop, seeds 0-2, reward at step 1000: Modal T4 0.603 ± 0.012 (0.611, 0.618, 0.579). Another entrant's
  Space (`drestaputra/sgprop-mnist-table4-repro`) reports 0.603 ± 0.012. A third entrant
  (`ayodejiades/neurips2026-repro-2605.27946`, Apple-silicon CPU) reports 0.550 ± 0.020, and our Modal CPU runs
  give 0.547 ± 0.031; CPU and GPU runs of a seed follow different trajectories (see the probe). Paper:
  0.521 ± 0.02.

### Run B: 40 seeds on CPU

`modal run modal_app.py::seeds`: backprop and sg_same at all five SG learning rates, seeds 0-39, sweep
arguments unchanged. 240 of 240 runs finished (exit 0) in 9 min 42 s wall time; single runs took 96 s to
557 s, 96,085 s (26.7 container-hours) in total. Containers ran on three clouds and on CPUs with and without
AVX-512 (AMD and Intel, by the vendor fields recorded for the `quick` runs).
`quick` later reran 20 of these runs (seeds 0-9 at lr 3e-5) on other containers: rewards agree to within
1e-7 and MSEs to a relative 4e-7. Full output: [`results/modal/seeds_cpu2/analysis/report.md`](results/modal/seeds_cpu2/analysis/report.md)
(written by [`analysis_seeds.py`](scripts/analysis_seeds.py) as committed before the runs; the author summarizer's
output on this sweep is in `results/modal/seeds_cpu2/author_summarizer_seeds_cpu2/`).

Clean evaluation reward, mean ± SEM over 40 seeds:

| Method | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop, paper (3 seeds) | 0.186 ± 0.0043 | 0.252 ± 0.011 | 0.363 ± 0.0091 | 0.438 ± 0.012 | 0.521 ± 0.02 |
| backprop | 0.184 ± 0.006 | 0.304 ± 0.008 | 0.418 ± 0.009 | 0.491 ± 0.010 | 0.547 ± 0.010 |
| sgprop, paper (3 seeds) | 0.223 ± 0.015 | 0.361 ± 0.0075 | 0.474 ± 0.0065 | 0.532 ± 0.013 | 0.602 ± 0.027 |
| sg_same lr 1e-5 | 0.220 ± 0.007 | 0.304 ± 0.011 | 0.371 ± 0.012 | 0.434 ± 0.014 | 0.479 ± 0.012 |
| sg_same lr 3e-5 | 0.207 ± 0.006 | 0.338 ± 0.009 | 0.427 ± 0.009 | 0.499 ± 0.010 | 0.546 ± 0.010 |
| sg_same lr 1e-4 | 0.136 ± 0.002 | 0.243 ± 0.005 | 0.360 ± 0.007 | 0.458 ± 0.006 | 0.527 ± 0.005 |
| sg_same lr 3e-4 | 0.109 ± 0.000 | 0.125 ± 0.001 | 0.158 ± 0.002 | 0.216 ± 0.004 | 0.288 ± 0.005 |
| sg_same lr 1e-3 | 0.104 ± 0.000 | 0.110 ± 0.000 | 0.117 ± 0.000 | 0.125 ± 0.001 | 0.134 ± 0.001 |

Paired gap sg_same minus backprop (same seed), 40 seeds, mean and 95% t-interval (bootstrap intervals in the
report agree to within 0.003):

| SG lr | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| paper | +0.037 | +0.109 | +0.111 | +0.094 | +0.081 |
| 1e-5 | +0.036 [+0.014, +0.058] | -0.000 [-0.027, +0.027] | -0.047 [-0.075, -0.019] | -0.057 [-0.093, -0.021] | -0.068 [-0.099, -0.037] |
| 3e-5 | +0.023 [+0.004, +0.041] | +0.033 [+0.010, +0.056] | +0.009 [-0.017, +0.036] | +0.009 [-0.021, +0.039] | -0.000 [-0.027, +0.027] |
| 1e-4 | -0.048 [-0.061, -0.034] | -0.061 [-0.080, -0.043] | -0.059 [-0.078, -0.039] | -0.033 [-0.055, -0.010] | -0.019 [-0.043, +0.004] |

SG lr 3e-4 and 1e-3 stay far below backprop (gap -0.08 to -0.41).

**Primary test** (plan item 2). The author summarizer's rule on seeds 0-9 (mean sg_same reward at step 1000:
1e-5 0.480, 3e-5 0.538, 1e-4 0.530, 3e-4 0.269, 1e-3 0.133) selects **lr 3e-5**. Gap on seeds 10-39 (30 seeds):

| | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop | 0.182 ± 0.007 | 0.308 ± 0.010 | 0.424 ± 0.010 | 0.494 ± 0.012 | 0.547 ± 0.012 |
| sg_same lr 3e-5 | 0.205 ± 0.008 | 0.340 ± 0.010 | 0.428 ± 0.012 | 0.506 ± 0.011 | 0.549 ± 0.011 |
| gap | +0.023 | +0.032 | +0.003 | +0.012 | +0.003 |
| 95% t-interval | [+0.002, +0.043] | [+0.005, +0.059] | [-0.030, +0.037] | [-0.024, +0.047] | [-0.029, +0.035] |
| bootstrap 95% | [+0.002, +0.042] | [+0.006, +0.057] | [-0.028, +0.035] | [-0.021, +0.044] | [-0.027, +0.033] |
| paper gap | +0.037 | +0.109 | +0.111 | +0.094 | +0.081 |

- The upper 95% bound is below the paper's gap at every step 400-1000 (0.059 < 0.109, 0.037 < 0.111,
  0.047 < 0.094, 0.035 < 0.081). Under the plan's first rule, **the paper's advantage is excluded and the
  falsification stands**, now with an interval rather than a failed significance check.
- The lower bound is above 0 only at steps 200 and 400. Same-batch sgprop at lr 3e-5 does give a small early
  advantage (about +0.02 to +0.03, also significant over all 40 seeds) that is gone by step 600. At step 400
  it is about 0.3 of the paper's gap.
- The test treats the paper's gap as a fixed number, but it comes from 3 seeds with their own SEMs. Allowing for
  them (our gap and the paper's as independent estimates, the paper's SE from the two Table 4 SEMs; normal
  approximation, after the results, review item 1.3, [`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md)), the difference is clear at steps 400-800
  and marginal at step 1000:

  | | Step 400 | Step 600 | Step 800 | Step 1000 |
  |---|---|---|---|---|
  | ours (30 seeds), gap ± SE | +0.032 ± 0.013 | +0.003 ± 0.016 | +0.012 ± 0.017 | +0.003 ± 0.016 |
  | paper (3 seeds), gap ± SE | +0.109 ± 0.013 | +0.111 ± 0.011 | +0.094 ± 0.018 | +0.081 ± 0.034 |
  | z, p (two-sided) | 4.09, 4e-5 | 5.45, 5e-8 | 3.33, 0.0009 | 2.11, 0.035 |

  With only 2 degrees of freedom on the paper's side, step 1000 is weaker than p = 0.035 suggests. The verdict
  rests on steps 400-800. Script: [`scripts/paper_sem_check.py`](scripts/paper_sem_check.py) (from the committed
  `primary_test.csv`; output in [`logs/paper_sem_check.log`](logs/paper_sem_check.log)). The pre-registered test is
  unchanged.
- At lr 1e-5, the lr the author summarizer picks on the three HF T4 seeds, sgprop is significantly *worse*
  than backprop at steps 600-1000 (40 seeds). This matches the third entrant's held-out seeds 3-9 (backprop
  0.547 ± 0.029, sgprop 1e-5 0.459 ± 0.053 at step 1000).

**What 3 seeds of this code can show** (plan item 3; all 9,880 3-seed subsets of seeds 0-39, same seeds for
both methods; try any subset in the [seed explorer](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946)):

- sgprop is ahead of backprop by more than the combined SEMs at every step 400-1000 (the claim's own check)
  in 2.7% of subsets at lr 3e-5, and in 2.7% when the SG lr is picked on the same 3 seeds with the author rule.
- **No subset** (0 of 9,880, at lr 3e-5 or with the per-subset lr pick) has a gap as large as the paper's at
  every step 400-1000.
- Each paper row on its own lies inside the range of 3-seed means, but at opposite ends: the paper's backprop
  row is at the 4th, 3rd, 8th and 23rd percentile of 3-seed backprop means at steps 400, 600, 800 and 1000,
  and its sgprop row at the 78th, 94th, 82nd and 96th percentile of 3-seed sg_same (lr 3e-5) means.
- The paper's SEMs are smaller than 3 seeds of this code usually give. The median 3-seed SEM is 2.3-4.6 times
  the paper's for backprop at steps 200-800 (1.5 times at step 1000) and 1.2-4.1 times for sgprop. At step 600
  only 7.0% (backprop) and 4.1% (sgprop) of 3-seed subsets have an SEM as small as the paper's.

**Gradient-estimation MSE** (x10^-3, mean ± SEM over 40 seeds, plan item 4):

| Method | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop, paper | 196 ± 9.6 | 222 ± 20 | 290 ± 15 | 335 ± 28 | 380 ± 15 |
| backprop | 166.6 ± 5.5 | 262.9 ± 6.3 | 349.1 ± 13.0 | 350.7 ± 10.3 | 359.3 ± 11.9 |
| sgprop, paper | 11.5 ± 1.9 | 13.6 ± 1.5 | 17.2 ± 1.9 | 17.4 ± 0.81 | 21.0 ± 0.73 |
| sg_same lr 3e-5 | 12.2 ± 0.9 | 14.1 ± 0.6 | 16.2 ± 0.7 | 16.4 ± 0.5 | 18.3 ± 0.5 |
| sg_same lr 1e-5 | 6.7 ± 0.2 | 6.4 ± 0.2 | 6.9 ± 0.4 | 6.3 ± 0.2 | 6.9 ± 0.2 |
| sg_same lr 1e-4 | 127.1 ± 5.2 | 240.4 ± 7.9 | 235.3 ± 9.0 | 246.8 ± 9.1 | 235.7 ± 8.8 |

![Gradient-estimation MSE at step 1000 on a log scale, paper vs ours, with the always-zero estimator of the same runs: backprop 380 and 359.3 (zero estimator 0.82), sgprop 21.0 and 18.3 (zero estimator 0.59)](results/figures/mse_vs_paper.svg)

Log scale; dots are means, whiskers ± 1 SEM (paper: 3 seeds, Table 4; ours: seeds 0-39). Gray: the MSE of an
estimator that always outputs zero on the same runs and step, `target_gradient_norm`² (the paper does not report
it). Drawn by [`scripts/plot_mse.py`](scripts/plot_mse.py) from `runs_long.csv` of the 40-seed analysis
([`results/modal/seeds_cpu2/analysis/runs_long.csv`](results/modal/seeds_cpu2/analysis/runs_long.csv)) and the
derived per-run file [`results/mse_baseline/seeds_cpu2_overall.csv`](results/mse_baseline/seeds_cpu2_overall.csv);
values in [`results/figures/mse_vs_paper.csv`](results/figures/mse_vs_paper.csv). Until 3 Dec the figure had no zero
estimator, a linear axis and the title "the part that replicates".

The MSE numbers reproduce at lr 3e-5: backprop's MSE is 19.6 times sgprop's at step 1000 (paper: about 18), and
both rows are close to the paper's. The ratio depends on the SG lr: 52 times at 1e-5, 1.5 times at 1e-4, and
below 1 at 3e-4 and 1e-3, where sgprop's MSE is 4,327 and 83,999 at step 1000. The lr with the closest MSE
match (3e-5) is also the one that the primary test selected. On the same runs an estimator that always outputs zero
has a lower MSE than both (0.59 and 0.82), so the number does not show that sgprop's gradients are closer to the
target (*What the MSE number measures*, below).

### The kind of problem

In plain words, from the numbers above:

- The reported reward advantage is not reproduced by the official code at the reported settings. Over 40
  seeds, same-batch sgprop at the best SG lr is ahead of backprop by about 0.03 at steps 200-400 and level with
  it at steps 600-1000. The paper's gaps (+0.08 to +0.11 at steps 400-1000) lie above every 95% upper bound.
- Seed choice does not explain the difference. None of the 9,880 3-seed subsets of these 40 seeds gives a gap
  as large as the paper's at every step 400-1000, whether or not the SG lr is picked on the same seeds. To
  match the table, 3 seeds would have to put backprop near the bottom of its spread and sgprop near the top at
  the same time.
- The paper's error bars are smaller than 3 seeds of this code usually produce (median 3-seed SEM 1.2-4.6 times
  the paper's), so the table looks more certain than 3 seeds of this code allow.
- Earlier follow-ups ruled out the entropy coefficient (0.0 instead of 0.01) and the SG lr (no lr gives an
  advantage at steps 600-1000). Device does not explain it either: the T4 runs (6 seeds, *Results*) and the
  CPU runs (40 seeds) agree.
- The number of SG steps per policy step does not explain it. Our runs take two SG micro-steps per policy step,
  as the authors' sweep script does; the paper's App. K.1 describes one step on the full batch. An independent
  reviewer's check of the one-step reading, with the same pre-registered design on its own VM, also excludes the
  paper's gap at steps 400-1000 (*Deviations*, "SG steps per policy step").
- `train.py`'s default policy lr for sgprop (3e-3, "their respective best lrs") does not explain it either. Over
  40 seeds at that lr, with the same pre-registered design, sgprop is behind backprop at steps 400-800 and level at
  step 1000, and with small SG lrs the policy collapses (*Open lead*).
- The main-experiment script does not explain it either (13 Dec, *Root-cause check* below). App. K.1 calls
  sgprop "the setting we used in our main experiments". The ablation script `train.py` takes its SG and policy
  updates from the same `trainers.py` as the main-experiment script `main.py`, so the two differ only in their
  settings. With `main.py` at the main experiments' SG lr 5e-3 (Table 1; outside the sweep's grid) and Table 4's
  policy lr 1e-3 and fixed λ = 0.5, sgprop hardly learns (0.114 at step 400, paper 0.361), while backprop does.
- The kind of problem is therefore a mismatch between the paper's Table 4 and its released code: the table
  cannot be reproduced from the code and settings it names. Our experiments do not show where the paper's
  numbers came from, for example another code version, setting or set of runs. We found no bug in the code
  that would explain it.

### Root-cause check: the main-experiment script (13 Dec)

The question: does Table 4's sgprop row come from the main-experiment code at the main experiments' SG lr? App.
K.1 gives "learning rate 1e-3", λ fixed at 0.5 and sgprop as "the setting we used in our main experiments", but no
SG lr. The main experiments use SG lr 0.005 (Table 1), which the ablation sweep's grid (1e-5 to 1e-3) leaves out.

[`scripts/mainpy_check.sh`](scripts/mainpy_check.sh) runs the authors' `exp-mnist-bandit/main.py` (`fb5c6e6`) for
backprop and sgprop, seeds 0-9: 1000 steps, policy lr 1e-3 for both, SG lr 5e-3, λ fixed at 0.5 (`--theta 0.5` for
the five layers, `--theta_momentum 1.0`), one SG step per policy step on the policy batch
(`--reuse_policy_batch_for_sg`), shared keys frozen in the SG phase, 10 classes, p_flip 0.4, SparseNet 5 x 200,
residual, batch 64, evaluation batch 4000. `main.py` has no entropy term and records the evaluation reward only (no
gradient MSE), at 20 evenly spaced steps (1, 53, ..., 1000); [`scripts/mainpy_check_report.py`](scripts/mainpy_check_report.py)
interpolates linearly to steps 200-1000 and pairs the two methods by seed.

| | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop, `main.py`, 10 seeds (mean ± SEM) | 0.184 ± 0.009 | 0.305 ± 0.018 | 0.390 ± 0.029 | 0.430 ± 0.026 | 0.481 ± 0.023 |
| backprop, paper Table 4 | 0.186 | 0.252 | 0.363 | 0.438 | 0.521 |
| sgprop, `main.py`, SG lr 5e-3, 10 seeds (mean ± SEM) | 0.105 ± 0.001 | 0.114 ± 0.002 | 0.124 ± 0.001 | 0.139 ± 0.004 | 0.178 ± 0.007 |
| sgprop, paper Table 4 | 0.223 | 0.361 | 0.474 | 0.532 | 0.602 |
| gap sgprop minus backprop, paired by seed (95% t-interval) | -0.079 [-0.101, -0.057] | -0.191 [-0.233, -0.149] | -0.266 [-0.332, -0.200] | -0.291 [-0.348, -0.234] | -0.303 [-0.355, -0.250] |
| paper gap | +0.037 | +0.109 | +0.111 | +0.094 | +0.081 |

- sgprop at this SG lr hardly learns at the Table 4 settings (0.178 at step 1000, against 0.481 for backprop), so
  Table 4's sgprop row did not come from the main experiments' SG lr at these settings. The main experiments' sgprop runs
  with adaptive λ and policy lr 5e-3 (Table 1); with λ fixed at 0.5 and policy lr 1e-3, the same SG lr fails here,
  as it did with the ablation script in our earlier diagnostic ([`results/diag_report.md`](results/diag_report.md),
  SG lr 5e-3: reward 0.104 to 0.123).
- Paper versions: the ablation (App. K.1, Table 4) is in v2 (7 Nov 2026); we did not find it in v1 (27 May 2026).
  The authors' ablation code was committed on 6 Nov 2026 (`554cf3d`); `fb5c6e6` after it changes only text. The
  dates do not point to an older code version.
- Deviations: a local aarch64 CPU, one thread per run (the 40 seeds ran on x86 CPUs on Modal; ARM and x86 runs of
  one seed take different paths, *x86 vs ARM CPU* above), 10 seeds, no cost; 16 min wall time for the 20 runs, 10 at a time.
  Logs: [`logs/mainpy_check/`](logs/mainpy_check/) (tqdm progress-bar updates removed, the final state kept);
  per-run CSVs and configs (absolute output path replaced by the relative one):
  [`results/mainpy_check/`](results/mainpy_check/), with the printed table in
  [`results/mainpy_check/report.md`](results/mainpy_check/report.md).

### Falsification script

[`falsify.sh`](falsify.sh) runs `modal run modal_app.py::quick`: backprop and sg_same at lr 3e-5 (the lr
selected on seeds 0-9), seeds 0-9, 20 CPU containers, then prints the gap table and the claim's own check.
Measured: 8 min 29 s wall time and about $0.13. Output ([`results/modal/quick_cpu2_report.md`](results/modal/quick_cpu2_report.md)):

| Step | backprop | sg_same lr 3e-5 | gap | 95% t-interval | paper gap |
|---|---|---|---|---|---|
| 400 | 0.294 ± 0.013 | 0.330 ± 0.014 | +0.036 | [-0.013, +0.085] | +0.109 |
| 600 | 0.400 ± 0.015 | 0.426 ± 0.014 | +0.026 | [-0.018, +0.070] | +0.111 |
| 800 | 0.482 ± 0.018 | 0.481 ± 0.023 | -0.000 | [-0.070, +0.069] | +0.094 |
| 1000 | 0.546 ± 0.016 | 0.538 ± 0.019 | -0.009 | [-0.071, +0.054] | +0.081 |

The claim's rule (higher than backprop by more than the combined SEMs at every step 400-1000) does not hold:
sgprop is higher at 1 of 4 steps (400), and the paper's gap is above the 95% upper bound at all 4 steps.
Since 6 Dec, `falsify.sh` ends with a PASS/DIFF line that compares the printed report with this committed one
([`scripts/check_rerun.py`](scripts/check_rerun.py); tolerance and tests in *Re-run on Modal*, level b).

Rerun with the Modal client 1.7.0 (2026-12-02, 16:29 UTC; award task): `bash falsify.sh --sweep quick_cpu2_modal170`
(a new sweep name, because `quick` skips runs already complete on the Volume) took 8 min 54 s, 507 s of it for the runs
($0.13 at list price for the run time, $0.22 billed), and printed a report byte-identical to the one above
([`results/modal/quick_cpu2_modal170_report.md`](results/modal/quick_cpu2_modal170_report.md); driver log in
[`logs/modal/`](logs/modal/), per-run summary in
[`results/modal/quick_cpu2_modal170_runs.jsonl`](results/modal/quick_cpu2_modal170_runs.jsonl)). Per run, rewards agree
with the earlier `quick` and `seeds` runs to within 6.1e-8 and MSEs to a relative 6.8e-7 (17 of the 20 containers had
AMD CPUs, 3 Intel CPUs with AVX-512).

Full reproduction: `modal run modal_app.py::table4`, `modal run modal_app.py::seeds`, then
`modal run modal_app.py::aggregate` (about 17 min wall time if the two sweeps run at the same time).

### Cost

Every Modal app run of this paper (nine, none failed or stopped; in the eighth, the open lead, Modal restarted
two preempted containers), with app id, hardware, runs, outcome and billed cost:
[`results/modal/attempts.md`](results/modal/attempts.md) ([`attempts.json`](results/modal/attempts.json)),
written by [`scripts/modal_attempts.py`](scripts/modal_attempts.py) from the Modal client output
([`logs/modal/console/`](logs/modal/console/)), the sweeps' progress logs and this app's rows of the billing exports
of 2026-12-02 ([`logs/modal/billing_report_2026-12-02.json`](logs/modal/billing_report_2026-12-02.json),
`modal billing report --start 2026-12-02 -r h --show-resources --json`, run at about 17:04 UTC that day) and
2026-12-03 ([`logs/modal/billing_report_2026-12-03.json`](logs/modal/billing_report_2026-12-03.json), run at
06:03 UTC, after the last hourly bucket of the open lead had closed) and 2026-12-06
([`logs/modal/billing_report_2026-12-06.json`](logs/modal/billing_report_2026-12-06.json), the end-to-end test of the
PASS/DIFF check). Total: $9.15.

Measured with `modal billing report` for the app `sgprop-2605-27946` (the Modal follow-up, probe to final
aggregate, 2026-12-02): **$5.34** of the $20 budget. By resource: T4 $1.36, CPU $2.94, memory $1.04,
network egress under $0.01. The report is per app and hour, so a split by step is not available; run time per
step (sum over runs):

| step | runs | hardware | wall time | run time, sum |
|---|---|---|---|---|
| probe | 10 | T4; CPU 0.5 core, 1 thread; CPU 1 core, 2 threads | 40 min (slowest: 1-thread CPU sg_fresh10) | 4,698 s |
| run A (`table4`) | 48 | T4, 1 core | 16 min | 7,258 s |
| run B (`seeds`) | 240 | CPU, 1 core, 2 threads | 10 min | 96,085 s |
| `quick` | 20 | CPU, 1 core, 2 threads | 8.5 min | 5,724 s |
| `aggregate` (twice) | 2 | CPU, 2 cores | about 2 min each | |

- The projection was $6.60-12.00 before the probe and about $5 after it. T4 came in as projected. CPU cost about
  twice the requested core-seconds (about $1.50 at the requested core): Modal bills the larger of request and
  use, so the CPU containers used more than the one core they requested. We did not measure per-container CPU
  use.
- Award task (2026-12-02, 16:29 UTC): one rerun of `falsify.sh` with Modal client 1.7.0 (sweep
  `quick_cpu2_modal170`, 20 runs, 5,950 s of run time): $0.22 by `modal billing report` (CPU $0.16, memory $0.06),
  against $0.13 at list price for the run time. All Modal work for this paper: $5.56 of the $20 budget.
- T4 containers were billed about 11 s each beyond their run time after the idle window was cut to 5 s (about
  80 s in the probe).
- Pass/fail check (2026-12-06, 09:39 UTC): one end-to-end `falsify.sh` run with client 1.7.0 and a new sweep name
  (`quick_cpu2_check1206`), so that the 20 runs ran again, to test `scripts/check_rerun.py` on a real run. Estimate
  before the run: about 9 min and $0.22 (the same 20 runs on 2 Dec). Measured: 8 min 51 s, 5,487 s of run time
  ($0.12 at list price), billed **$0.20** by `modal billing report` (CPU $0.15, memory $0.05;
  [`logs/modal/billing_report_2026-12-06.json`](logs/modal/billing_report_2026-12-06.json), run after the hourly
  bucket had closed). All Modal work for this paper: $9.15.

## Open lead: sg_same at policy lr 3e-3

`train.py` at the pinned commit keeps `DEFAULT_POLICY_LRS = {"backprop": 1e-3, "sg_same": 3e-3, "sg_fresh": 5e-3}`,
commented "their respective best lrs"; `sg_same` gets 3e-3 whenever `--policy-lr` is not passed. The sweep script
passes `--policy-lr 0.001` to every variant, and App. K.1 says 1e-3 for all methods, so all our runs use 1e-3. If the
paper's sgprop row came from runs at the default, Table 4 compares sgprop at 3e-3 with backprop at 1e-3. Found by the
independent review ([`cleanroom/review_report.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/review_report.md), "Not tested"). The claim says "same samples and learning
rate as backprop", so a gain at 3e-3 would not rescue it as stated, and the verdict does not depend on this test.
What it can do is name a likely source of the paper's numbers (*The kind of problem*).

### Design (fixed before the runs)

- **Runs:** `modal run modal_app.py::lead_policy_lr`: sg_same at policy lr 3e-3, the five SG lrs of the sweep
  (1e-5, 3e-5, 1e-4, 3e-4, 1e-3), seeds 0-39, two SG steps per policy step, all other arguments as in run B, on the
  same Modal hardware (CPU, 1 core, 2 threads, x86). 200 runs, sweep `seeds_cpu2_plr3e-3`. Backprop is not rerun:
  the comparison pairs each seed with the committed backprop row of run B (policy lr 1e-3, same seed, same
  hardware type; reruns of run-B runs on other containers agree to within 1e-7, *Independent re-runs*).
- **Analysis:** [`scripts/lead_policy_lr.py`](scripts/lead_policy_lr.py) joins the committed backprop rows and the
  new sg_same rows and runs the pre-registered 40-seed analysis (`analysis_seeds.full`) unchanged: the SG lr is
  chosen on seeds 0-9 by mean sg_same reward at step 1000 (the author summarizer's rule), and the paired gap
  sg_same minus backprop is estimated on seeds 10-39 (30 seeds) with a two-sided 95% t-interval per step
  (bootstrap interval next to it); the all-seed tables and the 3-seed subsets come with it. Run on run B's own
  sg_same rows as a stand-in, the script reproduces the committed primary test.
- **Decision** at steps 400-1000, held-out seeds, the selected SG lr (`lead_decide` in the script):
  1. *Reproduces the paper's gap*: the lower 95% bound is above 0 at every step and the paper's gap lies inside
     the 95% interval at every step. Then sg_same at policy lr 3e-3 is a candidate source of Table 4's sgprop
     row, and *The kind of problem* says so.
  2. *Ahead, but by less than reported*: the lower bound is above 0 at every step, and the paper's gap is above
     the upper bound at one step or more.
  3. *Excluded*: the paper's gap is above the upper bound at every step: policy lr 3e-3 does not explain the
     paper's numbers.
  4. Otherwise the interval at each step is reported as it is.
- **Secondary, descriptive:** the sg_same row at the selected lr on the held-out seeds next to the paper's sgprop
  row; the share of 3-seed subsets of seeds 0-39 whose gap reaches the paper's at all four steps 400-1000 (SG lr
  fixed, and picked per subset); the paired gaps at every SG lr over all 40 seeds.
- **Verdict:** stays *falsified (reward part)* whatever the outcome, because the claim fixes the learning rate. An
  outcome 1 changes the explanation, not the verdict, and is shown to the user before the README changes.

### Timing and cost estimate

- Compute is the same as run B's sg_same runs; only the policy lr value differs. Those 200 runs took 90,205 s of
  run time (452 s each on average, 449-453 s per SG lr), and run B was billed $3.48 for 96,085 s, about $0.036 per
  1,000 s. Estimate: **about $3.30** for the 200 runs plus container start-up, about 10 min wall time.
- Local timing run (aarch64 CPU, torch 2.5.1 CPU wheel, 2 threads, seed 0, SG lr 3e-5, policy lr 3e-3; the ARM
  trajectory differs from x86, so its numbers are not used): exit 0, 417 s, on a machine shared with
  another job (the 1e-3 run took 321 s on a quieter machine, *Local timing*). Log:
  [`logs/local_timing/sg_same_plr3e-3_seed0_t2.log`](logs/local_timing/sg_same_plr3e-3_seed0_t2.log). It ran
  while this design was being written, and its numbers were seen before the design was committed: on this
  ARM path the policy collapsed (entropy 0.003 at step 600, reward 0.09-0.16 at steps 600-1000). One ARM run
  of one seed says nothing about the x86 rows; the design was not changed after it.
- A cheaper two-stage run (seeds 0-9 at five lrs, then the selected lr on seeds 10-39: 80 runs, about $1.30)
  would decide the primary outcome too, but not the per-subset lr pick or the other lrs over 40 seeds.

### Result

Run on 3 Dec 2026 after the user's OK: `modal run modal_app.py::lead_policy_lr` (app `ap-fEUHul11AG5vKL7AbdPRMP`,
client 1.6.4, launched 04:49:29 UTC, finished 05:01:58 UTC). **200 of 200 runs ok** (exit 0, complete
`evaluations.csv`), on AMD and Intel CPUs as in run B. Modal preempted two containers (seed 37 at SG lr 3e-4 and
3e-5) about 6 min in and restarted them with the same input; both restarted runs finished ok, and the preempted
containers had not written to the Volume, so no partial attempt was kept. Run time: 247.9-625.2 s per run,
median 462 s. Files: [`results/modal/seeds_cpu2_plr3e-3/analysis/`](results/modal/seeds_cpu2_plr3e-3/analysis/)
(the outputs of `analysis_seeds.full`, `runs_long.csv` with the 200 new rows, and
[`lead_decision.md`](results/modal/seeds_cpu2_plr3e-3/analysis/lead_decision.md)),
[`results/modal/seeds_cpu2_plr3e-3_runs.jsonl`](results/modal/seeds_cpu2_plr3e-3_runs.jsonl), progress log
[`logs/modal/seeds_cpu2_plr3e-3_2026-12-03T044924Z.log`](logs/modal/seeds_cpu2_plr3e-3_2026-12-03T044924Z.log),
Modal client output [`logs/modal/console/lead_plr3e-3_console.log`](logs/modal/console/lead_plr3e-3_console.log),
analysis output [`logs/lead_policy_lr.log`](logs/lead_policy_lr.log); per-run logs indexed in
[`logs/modal/RUN_LOGS.md`](logs/modal/RUN_LOGS.md).

The rule on seeds 0-9 selects **SG lr 3e-4** (mean reward at step 1000). Gap sg_same at policy lr 3e-3 minus
backprop at 1e-3, held-out seeds 10-39 (30 seeds, paired by seed):

| | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|
| gap | -0.064 | -0.065 | -0.033 | -0.021 |
| 95% t-interval | [-0.087, -0.042] | [-0.091, -0.038] | [-0.063, -0.002] | [-0.049, +0.007] |
| paper gap | +0.109 | +0.111 | +0.094 | +0.081 |

**Outcome 3, excluded.** The paper's gap is above the upper bound at every step 400-1000; sg_same at policy lr
3e-3 is *behind* backprop at steps 400-800 (upper bounds below 0) and level at step 1000. Policy lr 3e-3 does not
explain the paper's numbers. The verdict is unchanged, as fixed in the design.

Secondary checks (descriptive, from `lead_decision.md`):

- The sg_same row at SG lr 3e-4 on the held-out seeds (0.244, 0.360, 0.461, 0.526 at steps 400-1000) is below the
  paper's sgprop row (0.361, 0.474, 0.532, 0.602) at every step, with the paper's value outside the 95% interval.
- 3-seed subsets of seeds 0-39: a gap at least the paper's at every step 400-1000 in 0 of 9,880 (SG lr 3e-4) and
  1 of 9,880 (0.01%, SG lr picked per subset); the claim's own check (ahead by more than the combined SEMs at
  every step 400-1000) in 0.0% and 0.3%.
- Over all 40 seeds no SG lr gives an advantage at steps 600-1000; the best, 1e-4, is ahead only at step 200
  (+0.042 [+0.019, +0.065]) and behind by 0.065-0.083 at steps 800-1000:

  | SG lr | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
  |---|---|---|---|---|---|
  | 1e-5 | -0.046 | -0.164 | -0.282 | -0.362 | -0.418 |
  | 3e-5 | -0.003 | -0.110 | -0.205 | -0.272 | -0.324 |
  | 1e-4 | +0.042 | +0.017 | -0.033 | -0.065 | -0.083 |
  | 3e-4 | -0.051 | -0.063 | -0.063 | -0.038 | -0.024 |
  | 1e-3 | -0.069 | -0.163 | -0.233 | -0.247 | -0.244 |
  | paper | +0.037 | +0.109 | +0.111 | +0.094 | +0.081 |

Why it falls behind (descriptive, written after the result; [`scripts/lead_entropy.py`](scripts/lead_entropy.py),
output in [`logs/lead_entropy.log`](logs/lead_entropy.log)): at policy lr 3e-3 with small SG lrs the policy
collapses. At step 1000 the policy entropy is below 0.1 nats on 38 of 40 seeds at SG lr 1e-5 and on 22 of 40 at
3e-5 (mean reward 0.128 and 0.223), against 0 of 40 at every SG lr with policy lr 1e-3 (run B). This is the
collapse the ARM timing run showed (*Timing and cost estimate*). The larger SG lrs avoid it but learn more
slowly than backprop.

Cost: estimate about $3.30; billed **$3.39** by `modal billing report` (CPU $2.53, memory $0.87; both hourly
buckets closed; [`logs/modal/billing_report_2026-12-03.json`](logs/modal/billing_report_2026-12-03.json)). The run
folders (`config.json`, `evaluations.csv`, `run.log`, `run_meta.json`) are in the results dataset under
[`modal/seeds_cpu2_plr3e-3/`](https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro/tree/main/modal/seeds_cpu2_plr3e-3)
(dataset commit `043c5a5`).

## What the MSE number measures

Post-hoc analysis (3 Dec 2026), added after the results. The point was raised by another entry in this hackathon
([ayodejiades/neurips2026-repro-2605.27946](https://huggingface.co/datasets/ayodejiades/neurips2026-repro-2605.27946),
[README](https://huggingface.co/datasets/ayodejiades/neurips2026-repro-2605.27946/blob/a627f04bb9551b1a04c1a1443ee43e89afa3a872/README.md),
"In plain words" and section 3): the clean target gradient is small, so an estimator that always outputs zero gets a
lower MSE than sgprop. Checked here on our runs, with our own script and numbers; no training runs.

**What the metric is.** At each checkpoint, `evaluate_estimators` in the authors' `ablations/mse/train.py` (pinned
`fb5c6e6`) draws 256 test images, samples one action per image from the policy and one noisy reward (flipped with
probability 0.4). Each estimator gives one gradient per image, g_i: backprop the REINFORCE gradient of that image's
loss, sgprop the same with the synthetic-gradient mixing hooks. The target t (`exact_clean_target`) is one vector per
run and step: the exact gradient of the clean objective (probability of the correct label, plus the entropy term)
averaged over the same 256 images. The reported MSE is (1/256) Σ_i ||g_i − t||² over the five hidden layers (scope
`overall`, `mean_squared_l2_error`). An estimator that always outputs zero therefore has MSE ||t||² exactly, and
every run logs ||t|| (`target_gradient_norm`), next to the mean per-image norm ||g_i||, the mean cosine with t and
the mean share of entries whose sign matches t's. (Checked on all 288 files: the `overall` values equal the sum of
the five layer scopes, to float32 rounding.) The target is an average over 256 images, while each estimate comes from
one image, one sampled action and one noisy reward, so one estimate can be much larger than the target. The estimates
are also centred elsewhere: for a given action the noisy reward has mean 0.4 + 0.2 × the clean reward, so backprop's
per-image estimates average, over actions and reward noise, to 0.2 times the reward part of t plus its entropy part
(our reading of the code; not a logged number).

**Step 1000, 40 seeds** (run B on CPU; MSE and zero estimator x10^-3, mean ± SEM; MSE / zero is the ratio of the
means, per-run range in brackets; norms are means over seeds):

| Runs, estimator | MSE | always-zero estimator | MSE / zero | estimator norm / target norm | mean cosine | sign agreement |
|---|---|---|---|---|---|---|
| backprop runs, backprop | 359.3 ± 11.9 | 0.816 ± 0.106 | 440 [103, 1579] | 0.270 / 0.027 = 10.0 | +0.015 ± 0.003 | 0.504 ± 0.001 |
| sg_same lr 3e-5 runs, sgprop | 18.3 ± 0.5 | 0.594 ± 0.054 | 31 [14, 143] | 0.128 / 0.023 = 5.5 | +0.007 ± 0.007 | 0.502 ± 0.002 |
| sg_same lr 3e-5 runs, backprop (same images and target) | 288.9 ± 10.0 | 0.594 ± 0.054 | 487 [187, 2004] | 0.238 / 0.023 = 10.2 | +0.012 ± 0.003 | 0.503 ± 0.001 |

MSE / always-zero estimator at every checkpoint (means over 40 seeds):

| Runs, estimator | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
|---|---|---|---|---|---|
| backprop runs, backprop | 578 | 457 | 452 | 445 | 440 |
| sg_same lr 3e-5 runs, sgprop | 36 | 25 | 26 | 26 | 31 |
| sg_same lr 3e-5 runs, backprop | 592 | 491 | 463 | 455 | 487 |

- The numbers reproduce: backprop's MSE is 19.6 times sgprop's (paper: about 18). On the same runs, the always-zero
  estimator is lower than both, at every step 200-1000 and in every one of the 40 runs of each: at step 1000, 31
  times below sgprop and 440 times below backprop. In every run the mean estimator norm is more than twice the
  target norm, which by itself puts the MSE above ||t||² (E||g − t||² ≥ (E||g|| − ||t||)²).
- sgprop's MSE is lower because its estimates are smaller. Its mean per-image norm is about half of backprop's
  (0.128 against 0.270 in the backprop runs and 0.238 in the same runs). Since |E⟨g, t⟩| ≤ ||t|| E||g||, the logged
  columns bound the second moment E||g||² to MSE − ||t||² ± 2 ||t|| E||g||: between 11.7 and 23.8 x10^-3 for sgprop
  and between 343.7 and 373.2 for backprop at step 1000, so the MSE is mainly the size of the estimates.
- In direction, sgprop's estimates are no closer to the target than backprop's. Inside the sg_same runs both
  estimators see the same 256 images and the same target, so they can be compared run by run; the comparison with
  the backprop runs pairs each seed's sg_same run with its backprop run (different policies and targets).
  sgprop minus backprop, mean and 95% t-interval over the 40 seeds:

  | | Step 200 | Step 400 | Step 600 | Step 800 | Step 1000 |
  |---|---|---|---|---|---|
  | mean cosine, sgprop | +0.027 | +0.028 | +0.022 | +0.021 | +0.007 |
  | mean cosine, backprop in the same runs | +0.039 | +0.024 | +0.021 | +0.017 | +0.012 |
  | difference, paired by run | -0.011 [-0.034, +0.011] | +0.005 [-0.023, +0.032] | +0.001 [-0.023, +0.025] | +0.004 [-0.017, +0.024] | -0.005 [-0.021, +0.011] |
  | mean cosine, backprop runs | +0.038 | +0.028 | +0.029 | +0.023 | +0.015 |
  | difference, paired by seed | -0.010 [-0.036, +0.016] | +0.000 [-0.028, +0.029] | -0.007 [-0.033, +0.018] | -0.002 [-0.022, +0.019] | -0.008 [-0.023, +0.007] |
  | sign agreement difference, paired by run | -0.001 [-0.007, +0.006] | +0.004 [-0.002, +0.010] | +0.003 [-0.002, +0.008] | +0.002 [-0.004, +0.007] | -0.000 [-0.004, +0.004] |

  Every interval contains 0. Both estimators lean only slightly towards the target: at step 1000 the mean cosine is
  +0.015 [+0.009, +0.021] for backprop (backprop runs) and +0.007 [-0.008, +0.021] for sgprop, and the sign
  agreement is 0.502-0.509 at every step for both, close to the 0.5 of random signs.
- Other SG learning rates (secondary, step 1000, 40 seeds, sg_same runs): every sgprop MSE is above the zero
  estimator's. At SG lr 1e-5, the lowest MSE, sgprop's cosine is a little above backprop's in the same runs.

  | SG lr | reward | sgprop MSE | always-zero | MSE / zero | norm ratio | cosine, sgprop | cosine difference sgprop − backprop, paired by run |
  |---|---|---|---|---|---|---|---|
  | 1e-5 | 0.479 | 6.92 | 0.381 | 18 | 3.8 | +0.035 | +0.019 [+0.002, +0.035] |
  | 3e-5 | 0.546 | 18.3 | 0.594 | 31 | 5.5 | +0.007 | -0.005 [-0.021, +0.011] |
  | 1e-4 | 0.527 | 235.7 | 1.129 | 209 | 14.2 | +0.003 | -0.008 [-0.027, +0.011] |
  | 3e-4 | 0.288 | 4,327 | 0.634 | 6,829 | 80.2 | +0.003 | +0.023 [+0.009, +0.038] |
  | 1e-3 | 0.134 | 83,999 | 0.126 | 666,736 | 791 | -0.000 | +0.056 [+0.046, +0.066] |

  At 3e-4 and 1e-3 the positive differences come from backprop's negative cosine in those runs (-0.020 and -0.056),
  not from sgprop's (about 0).
- Table 4 rerun (T4, seeds 0-2, step 1000): the always-zero estimator is lower here too. backprop 350.6 ± 47.0 against
  an always-zero estimator of 0.951 (369 times), sgprop (sg_same lr 3e-5) 18.0 ± 1.1 against 0.492 (37 times); the
  fresh-predictor rows that match the paper's sgprop-5 and sgprop-10 (5.8 and 5.4) are 12 and 15 times their zero
  estimator. The paper does not report ||t||, so the zero estimator of the paper's own runs is not known.
- What the logged columns cannot give: the MSE after the best rescaling of each estimator,
  min_c (1/256) Σ_i ||c g_i − t||² = ||t||² − (E⟨g, t⟩)² / E||g||², needs E⟨g, t⟩ and E||g||², which are not logged
  (the runs log the mean norm and the mean cosine). Since c = 0 is allowed, it is at most ||t||² for every estimator.
  Nor do they give the sign agreement of the zero estimator (`torch.sign(0)` matches only entries where t is exactly
  0, and that share is not logged), or any per-image spread. We did not add runs to get them.

So the paper's statement that sgprop's per-sample gradient-estimation MSE is about 18 times lower than backprop's is
true as defined, and our runs reproduce it. As a measure of how close the estimates are to the clean gradient, the
number mostly reflects how small the estimates are: an estimator that always outputs zero would rank first, and
sgprop's estimates agree with the target in direction (cosine, sign) no better than backprop's.

Command and files: `python scripts/mse_baseline.py` ([`scripts/mse_baseline.py`](scripts/mse_baseline.py); CPU, 12 s in
the log, most of it the download) downloads the 288 `evaluations.csv` files of `seeds_cpu2` and `table4_t4` from the results dataset at revision
`043c5a5ed049fd70fa7f783a81f00a91a2f30572` (SHA-256 in
[`results/mse_baseline/inputs_sha256.txt`](results/mse_baseline/inputs_sha256.txt)), finds all 288 byte-identical to
our local copies, and writes one row per run, step and estimator at scope `overall`
([`seeds_cpu2_overall.csv`](results/mse_baseline/seeds_cpu2_overall.csv),
[`table4_t4_overall.csv`](results/mse_baseline/table4_t4_overall.csv): reward, MSE, zero estimator, estimator and
target norm, cosine, sign agreement). Their reward and MSE columns equal the committed per-run rows of the earlier
analyses exactly (1,200 and 240 rows). From these two files alone it writes
[`results/mse_baseline/report.md`](results/mse_baseline/report.md) (the tables above) and
[`summary.csv`](results/mse_baseline/summary.csv) (every statistic per row and step); `python scripts/mse_baseline.py --analyze-only` and re-run
level a (`scripts/recompute_from_csv.py`) recompute both without the Hub. Output:
[`logs/mse_baseline.log`](logs/mse_baseline.log).

## Verdict

**Falsified** (the reward part). The gradient-MSE number reproduces, but it does not show more accurate gradients: an
estimator that always outputs zero has a lower MSE than both methods on the same runs (*What the MSE number measures*).

After the Modal follow-up (40 seeds; test fixed before the new runs): with the official code at the Table 4
settings, same-batch sgprop at the best SG learning rate (3e-5, chosen on seeds 0-9 by the author summarizer's
rule) is level with backprop at steps 600-1000. On the 30 held-out seeds the 95% upper bounds of its advantage
(+0.059, +0.037, +0.047, +0.035 at steps 400-1000) are all below the paper's gaps (+0.109, +0.111, +0.094,
+0.081), so an advantage of the reported size is excluded (allowing for the paper's own SEMs: clearly at steps
400-800, marginally at step 1000, p about 0.035). A small early advantage (about +0.03 at steps
200-400) is real and gone by step 600. No 3-seed subset of the 40 seeds reproduces the paper's gap at every step
400-1000, with or without picking the SG lr on those seeds. The paper's error bars are 1.2-4.6 times smaller than
the median 3-seed SEM of this code. The kind of problem: the paper's Table 4 does not match what its released
code produces at the stated settings, and seed choice, SG lr, entropy coefficient and device do not explain
the difference; nor does one SG step per policy step instead of two (an independent reviewer's check on held-out
seeds 10-29), nor `train.py`'s default sgprop policy lr of 3e-3 (40 seeds, test fixed before the runs: sgprop
falls behind backprop). We cannot tell from our runs where the paper's numbers came from. The gradient-MSE numbers
reproduce at SG lr 3e-5 (about 20 times lower than backprop at step 1000; paper about 18), and the sgprop-5 and
sgprop-10 rows reproduce closely. What the MSE shows is narrower than "more accurate": on the same runs an estimator
that always outputs zero is 31 times below sgprop and 440 times below backprop at step 1000, sgprop's lower MSE comes
from smaller estimates, and its estimates agree with the target in direction (cosine, sign agreement) no better than
backprop's (post hoc, 3 Dec; point raised by another hackathon entry). The Modal Table 4 rerun is byte-identical to the
earlier HF T4 sweep.

Earlier verdict (ML Intern, 3 and 6 seeds; kept as written): with the authors' own Table 4 sweep script at the pinned commit, same-batch
sgprop is never higher than backprop by more than the combined SEMs at steps 400-1000 (the claim's
falsification rule), over 3 seeds or 6. Over 6 seeds the two are indistinguishable, and the paper's gap of
about 0.1 is 1.5-2.6 standard errors away from ours. The gradient-MSE part replicates (about 19x lower), and
the sgprop-5 and sgprop-10 rows reproduce closely. What we can show: the code's seed-to-seed spread is several
times larger than the paper's error bars, so 3 seeds cannot support the claimed separation. This does not show
that the authors' numbers are wrong; neither the entropy coefficient nor the SG learning rate explains the gap,
and the SG learning rate behind Table 4 is not stated.

Note (3 Dec 2026): the earlier verdicts above and on the Space say "the gradient-MSE part replicates". That is true of
the number, which our runs reproduce; it does not show more accurate gradients, because an estimator that always
outputs zero has a lower MSE than both methods on the same runs (*What the MSE number measures*). The earlier text is
kept as written.

## Artifacts

- Run script: [`setup.sh`](setup.sh) then [`run_all.sh`](run_all.sh) (clones the author code at the pinned commit,
  installs the pinned environment, runs the 48-run sweep, the author summarizer and [`aggregate.py`](scripts/aggregate.py);
  [`pusher.py`](scripts/pusher.py) uploads results to the Hub while the sweep runs). Needs one CUDA GPU. Follow-up:
  [`diag_run.sh`](scripts/diag_run.sh) (21 runs) and [`diag_aggregate.py`](scripts/diag_aggregate.py).
- Environment: [`env/requirements.txt`](env/requirements.txt); full freeze in
  [`results/environment.txt`](results/environment.txt); [`results/torch_versions.txt`](results/torch_versions.txt),
  [`results/nvidia_smi.txt`](results/nvidia_smi.txt)
- Results: [`results/`](results/) (report, Table 4 comparison with all SG learning rates, per-run long CSV,
  author summarizer outputs, follow-up tables `diag_report.md` and `diag_runs_long.csv`; follow-up environment
  in `environment_diag.txt`). The 21 follow-up runs (evaluations and logs) are in the results dataset under
  `results/diag_20261201-090908/`.
- Logs: [`logs/sweep_full.log`](logs/sweep_full.log) (driver log), [`logs/DRIVER_LOG_NOTE.md`](logs/DRIVER_LOG_NOTE.md)
  (run history). The 48 per-run logs (about 10 MB) stay on the Hub; [`logs/RUN_LOGS.md`](logs/RUN_LOGS.md) lists
  them with links and SHA-256 hashes.
- Modal follow-up (Claude Code):
  - [`modal_app.py`](modal_app.py) (entry points `probe`, `table4`, `seeds`, `aggregate`, `quick`),
    [`falsify.sh`](falsify.sh), [`analysis_seeds.py`](scripts/analysis_seeds.py) (40-seed analysis, committed before
    run B), [`compare_hf.py`](scripts/compare_hf.py) (parity with the HF runs), [`index_modal_logs.py`](scripts/index_modal_logs.py),
    [`local_timing.sh`](scripts/local_timing.sh).
  - Environment: the image definition in `modal_app.py`, [`env/requirements.txt`](env/requirements.txt),
    [`env/requirements-analysis.txt`](env/requirements-analysis.txt); package freeze and machine info of the
    image in [`results/modal/environment_modal.txt`](results/modal/environment_modal.txt).
  - Results: [`results/modal/`](results/modal/): per-sweep run summaries (`*_runs.jsonl`), the Table 4
    outputs and HF parity (`table4_t4/`), the 40-seed analysis and author summarizer (`seeds_cpu2/`), the quick
    report and the `aggregate.log`.
  - Logs: [`logs/modal/`](logs/modal/) (driver log of every Modal launch) and
    [`logs/modal/RUN_LOGS.md`](logs/modal/RUN_LOGS.md) (all 538 per-run logs with SHA-256: the 318 runs of the
    Modal follow-up, the 20 of the client 1.7.0 rerun and the 200 of the open lead; the run directories are in the results dataset under
    `modal/`); local timing logs in [`logs/local_timing/`](logs/local_timing/). The client 1.7.0 rerun against the
    earlier runs: [`results/modal/quick_cpu2_modal170_vs_earlier.md`](results/modal/quick_cpu2_modal170_vs_earlier.md)
    ([`scripts/compare_reruns.py`](scripts/compare_reruns.py)).
- Presentation (award task, Claude Code): [`scripts/recompute_from_csv.py`](scripts/recompute_from_csv.py) (re-run
  level a), [`scripts/plot_gap.py`](scripts/plot_gap.py), [`scripts/plot_mse.py`](scripts/plot_mse.py) and
  [`results/figures/`](results/figures/) (the gap and MSE figures, SVG, PNG and the plotted values), [`scripts/stage_space.sh`](scripts/stage_space.sh) (assembles the Space folder),
  [`hub/index.html`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/hub/index.html) (the Space page) and [`hub/space_card_ml_intern.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/hub/space_card_ml_intern.md)
  (the Space card before this task), [`logs/recompute_from_csv.log`](logs/recompute_from_csv.log).
- The falsification and the re-run in one screen (Claude Code, 6 Dec; task
  [`tasks/falsify_modal_polish_task.md`](https://github.com/goodboychan/hf-neurips-repro/blob/main/tasks/falsify_modal_polish_task.md)): the plain-words summary and the
  re-run table at the top, [`scripts/check_rerun.py`](scripts/check_rerun.py) (the PASS/DIFF line at the end of
  `falsify.sh`), its local tests [`scripts/test_check_rerun.py`](scripts/test_check_rerun.py) with
  [`logs/check_rerun_test.log`](logs/check_rerun_test.log), the end-to-end Modal test of 6 Dec (*Independent
  re-runs*), and the seed explorer's always-zero estimator view.
- What the MSE number measures (Claude Code, 3 Dec, post hoc): [`scripts/mse_baseline.py`](scripts/mse_baseline.py),
  [`results/mse_baseline/`](results/mse_baseline/) (per-run files at scope `overall`, report, summary, input SHA-256),
  [`logs/mse_baseline.log`](logs/mse_baseline.log); the MSE figure redrawn with the always-zero estimator.
- Seed explorer ([Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946)): pick 3 of the 40 seeds and an SG lr to see what a paper with those seeds
  would print, whether the claim's own check passes, and where that subset sits among all 9,880, and (since 6 Dec) the
  gradient MSE of backprop and sgprop for those seeds next to an always-zero estimator; it reads the
  committed rows and runs no training, and [`explorer/test_explorer.py`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/explorer/test_explorer.py) checks it against
  `subsets.json`, `primary_test.csv` and `results/mse_baseline/summary.csv` ([`explorer/logs/test_explorer.log`](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2605.27946-synthetic-gradients-bandit/explorer/logs/test_explorer.log)).
- Run dashboard (Trackio): [project `2605_27946-sgprop`](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2605_27946-sgprop&smoothing=0&run_filter=%5Eseeds_cpu2%2F%28backprop%7Csg_same%2F3e-5%29%2F): all 488 runs (40-seed sweep, Table 4 rerun on T4, open lead), reward and gradient MSE at steps 200-1000; opens on backprop and sg_same at SG lr 3e-5, 40 seeds. Values imported
  from the committed files and checked one by one ([`dashboard/`](https://github.com/goodboychan/hf-neurips-repro/blob/main/dashboard/README.md)). Agent trace of the dashboard
  (Claude Code, the same session built it for all five papers): [chans/neurips26-repro-traces · 2c06199c.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/2c06199c.jsonl)
- Agent traces (Hub dataset `chans/neurips26-repro-traces`):
  - [d031a62d.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/d031a62d.jsonl): the full ML Intern session (Table 4 sweep and follow-up), tool calls included
  - [881662ec.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/881662ec.jsonl): the Claude Code session of the Modal rerun and 40 seeds, tool calls
    included (home path, username and email replaced; account metadata and system prompt snapshots removed)
  - [881662ec-subagent-a94bba6e.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/881662ec-subagent-a94bba6e.jsonl): a subagent of that session (reads
    the Modal pricing page)
  - [9b21aab5.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/9b21aab5.jsonl): the Claude Code session that prepared this folder for judging (layout, re-run
    levels, the client 1.7.0 rerun, the gap figure), tool calls included
  - [e6a0339a.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/e6a0339a.jsonl): the Claude Code session that added the pre-registration section, the
    Modal run list, the figure subtitle, the closing summary of `recompute_from_csv.py` and the shorter page (the same
    session did this for 2605.25267 and 2509.23209), tool calls included; a list of other local sessions was removed
  - [lor-cleanroom-2026-12-02.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl): the clean-room re-run on a fresh x86 VM by
    another agent (Lor; run 3 is this paper)
  - [f7620678.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/f7620678.jsonl): the Claude Code session that applied the
    independent review (`aggregate.py` fix, wording 1.1-1.4, settings table, the open lead on Modal; the same session
    did this for 2605.25267), tool calls included
  - [75e34782.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/75e34782.jsonl): the Claude Code session of the UI pass (the paper's SE on
    the gap figure, the step-1000 MSE figure, shared page style; the same session did this for the other four
    pages and the explainer), tool calls included
  - [0aae53a5.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/0aae53a5.jsonl): the Claude Code session of
    *What the MSE number measures* (the always-zero estimator, the redrawn MSE figure, the reworded MSE lines), tool
    calls included
  - [db001e54.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/db001e54.jsonl): the Claude Code session that built the seed explorer, tool calls included
  - [2c06199c.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/2c06199c.jsonl): the Claude Code session that built the Trackio dashboard (all five papers),
    tool calls included
- HF Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.27946
