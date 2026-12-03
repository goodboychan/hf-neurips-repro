# Checks by another agent

Judges re-run submitted code, so two of our reproductions' checks were given to an agent that had not worked on
this repo: Lor, on a fresh cloud VM, with public resources only (no logins, tokens, uploads or pushes).

## 1. Clean-room re-run (2026-12-02, done)

- Task: [`task.md`](task.md): re-run three finished reproductions on a fresh x86 VM with nothing preinstalled,
  from each folder's own instructions, and compare with the numbers we report.
- Report: [`cleanroom_report.md`](cleanroom_report.md), as delivered (repo commit `f5e6e5f`).
- Agent trace: [chans/neurips26-repro-traces · lor-cleanroom-2026-12-02.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl)
  (converted to the Hub's trace format; the Lor system prompt, app context and account, sandbox and connection
  ids were removed).
- Machine: `ubuntu:24.04` image, 8 vCPU AMD (no AVX-512), 16 GiB, Python 3.12.3; about 2 h of VM time.

| Paper | What ran | Wall time | Largest difference from our results | Result |
|---|---|---|---|---|
| [2508.18741](../papers/2508.18741-soft-brm-statistical-complexity/) | `run_reproduction.sh` (both seed sets and the T = 80,000 check) | 62 min | 0 in both `summary.json` files; `tables.tex` identical; seed-0 raw files vs the authors' 1.5e-12 | re-runs as documented |
| [2605.05755](../papers/2605.05755-icrl-transformer-theory/) | `python run_all.py --workers 8` (10 trainings, evaluation) | 43 min | 0 in all 280 values of `results/ours.json` | re-runs as documented |
| [2605.27946](../papers/2605.27946-synthetic-gradients-bandit/) | backprop and sg_same (lr 3e-5), seed 0, on the CPU | 6.5 min | reward 3.05e-8, MSE 2.8e-9 against `runs_long.csv` | re-runs as documented |

The report's four findings did not stop a run. What we changed:

1. 2508.18741 `run_reproduction.sh` ran an unpinned `pip install numpy matplotlib` and needs `python` and `pip`
   on PATH: it now installs the pinned `env/requirements.txt`, and its header says to run it in a virtual
   environment.
2. 2508.18741: the time estimate in the script now gives the 62 min of the VM, and the closing message says
   "about 1e-12 (largest absolute difference: 1.5e-12 on an x86 VM)" instead of "<1e-12".
3. 2605.05755 `run_all.py` writes a fixed "Deviations" text about the original runs into every new
   `results.md`: the text now says so and points to `environment.json` and `runtime.json` for the machine of the
   run. The script header pins `huggingface_hub` and `trackio`.
4. 2605.27946 had no local script for the CPU runs: [`scripts/cpu_parity.sh`](../papers/2605.27946-synthetic-gradients-bandit/scripts/cpu_parity.sh)
   runs them and compares with the committed rows.

## 2. Independent review of two verdicts (2026-12-03, done; fixes pending)

- Task: [`review_task.md`](review_task.md): look for a bug in our own pipeline that could change the 2605.27946
  (falsified) or 2605.25267 (inconclusive) verdict, as a reviewer.
- Report: [`review_report.md`](review_report.md), as delivered (repo commit `f8e6e43`).
- Agent traces: [chans/neurips26-repro-traces · lor-review-2026-12-03.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-review-2026-12-03.jsonl)
  and its sub-agent (the 2605.25267 reading),
  [lor-review-2026-12-03-subagent.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-review-2026-12-03-subagent.jsonl)
  (converted to the Hub's trace format; the Lor system prompt, app context and ids were removed).
- Machine: `ubuntu:24.04` VM, 8 vCPU, 16 GiB, 1 h 41 min; 50 CPU runs of 2605.27946 (4 parity runs, 46 for the
  one-step check), plus reading on Lor's own sandbox.
- VM scripts and output, as delivered (paths are the VM's): [`runs.sh`](runs.sh) runs the jobs four at a time
  from [`jobs.txt`](jobs.txt) (the queue was replaced twice, so the file holds all three versions with comments;
  give `runs.sh` one version without the comment lines), [`compare.py`](compare.py) compares them with
  `runs_long.csv`, and [`compare_out.md`](compare_out.md) is its full output (parity spot checks, and the
  one-step check at SG lr 3e-5, 1e-4 and 3e-4). The columns taken from the repo (backprop, committed two-step
  `sg_same`, the parity rows) were recomputed from `runs_long.csv` and match; the one-step columns come from the
  VM only. The one-step grid has no SG lr 1e-5 (queued in version 1, stopped before it started), and SG lr 3e-4
  stopped at seeds 0-5.

| Paper | Verdict | Reviewer's line | Findings |
|---|---|---|---|
| [2605.27946](../papers/2605.27946-synthetic-gradients-bandit/) | falsified (reward part) | verdict stands with these changes | 1.1 `sg_same` takes two SG steps per policy step (authors' sweep script) where the paper describes one; the reviewer's one-step check on held-out seeds still excludes the paper's gap at steps 400-1000. 1.2 `scripts/aggregate.py` skips the gap and MSE-ratio lines (`"na"` vs `"none"`). 1.3 allowing for the paper's own SEMs, the gap is clearly excluded at steps 400-800 and marginally at step 1000. 1.4 the lr-choice text says steps 400-1000; the code averages 200-1000 (same pick). Four VM re-runs match `runs_long.csv` to 6.1e-8 and land on the right seeds. Open lead: `train.py` lists policy lr 3e-3 as sg_same's best. |
| [2605.25267](../papers/2605.25267-q-barrier-safe-icrl/) | inconclusive | verdict stands with these changes | 2.1 the retrained Q-Barrier is evaluated without the `std` uncertainty term it was trained with. 2.2 only the cost maps are edge-oriented, not the goals. 2.3 the released checkpoint's cost is compared only with Figure 1, not with Table 6. 2.4 paper/code differences (budget reset, ensemble max vs mean). 2.5 the training logs' validation returns are not reported. 2.6 lower cost at lower return is not "the direction of the claim". Suggests a cheaper decisive test (SCARED alone to epoch 2,100, about $560). |

All findings were checked against the repo and hold. They are being applied by a separate session:
[`../tasks/review_fixes_task.md`](../tasks/review_fixes_task.md).
