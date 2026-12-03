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

## 2. Independent review of two verdicts (2026-12-03, done; fixes applied the same day)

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

All findings were checked against the repo and hold. A separate session applied them on 3 Dec
([`../tasks/review_fixes_task.md`](../tasks/review_fixes_task.md); Claude Code; agent trace
[f7620678.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/f7620678.jsonl)). Neither verdict changed.

| Finding | What changed | Commit |
|---|---|---|
| 1.1 SG steps per policy step | Reworded: *Deviations* ("SG steps per policy step") and *The kind of problem* say that `sg_same` takes two SG micro-steps (the sweep script's `SG_SAME_STEPS=2`) where App. K.1 describes one, and give the reviewer's one-step check (SG lr 1e-4, held-out seeds 10-29, paper's gap excluded at steps 400-1000) as numbers from the reviewer's VM, with its limits; also on the page | `9449621`, `68c9954` |
| 1.2 `aggregate.py` skipped two lines | Fixed (`"na"` → `"none"`). `scripts/recompute_from_csv.py` regenerates the Modal Table 4 comparison, which now has the 4 "NOT higher" lines and the MSE ratio (19.5x), and checks it against the HF-run `results/table4_comparison.md`: byte-identical, "10 of 10 outputs match" | `8a7b021` |
| 1.3 paper's own SEMs | Reworded, plus a script: [`scripts/paper_sem_check.py`](../papers/2605.27946-synthetic-gradients-bandit/scripts/paper_sem_check.py) gives z 4.09, 5.45, 3.33, 2.11 (p 4e-5 to 0.035) at steps 400-1000; the README says clear at 400-800, marginal at 1000. Pre-registered test unchanged (row in *Pre-registration*) | `9449621` |
| 1.4 lr-choice text | Reworded: the headline lr is the best mean over steps 200-1000, as `aggregate.py` computes (400-1000 picks the same 3e-5); README and page | `9449621`, `68c9954` |
| Open lead: policy lr 3e-3 | Run: design and decision rule committed before the runs (`2be2a44`), then 200 Modal CPU runs (sg_same at policy lr 3e-3, five SG lrs, seeds 0-39) against run B's backprop rows. Outcome *excluded*: at the selected SG lr 3e-4 sgprop is behind backprop at steps 400-800 and level at 1000; with small SG lrs the policy collapses. README section *Open lead*, page, run folders in the results dataset | `2be2a44`, `b229b6b`, `db7769d` |
| 2.1 evaluation shield | Reworded (the retrained Q-B was also evaluated without the training-time `std` term), plus a `:std` shield mode in `modal_app.py` (needs Hydra `+` keys and kappa 1.0; the review's one-line override would have been refused or done nothing) and an extra row from a full re-evaluation of the epoch-130 Q-B with it: against the preset shield on the same 100 tasks, return −0.001 ± 0.001 and cost +0.02 ± 0.01 per task, so the gap does not explain the missing return gain (Q-B with its own shield is still −0.048 ± 0.050 in return against SCARED); Modal $1.53 with the `hub:` smoke tests (estimate $1.35) | `ec026f8`, `7dfc453`, `6fd9578` |
| 2.2 "edge-oriented OOD tasks" | Reworded in our own text ("100 test tasks with edge-oriented (OOD) cost maps"), a note after the quoted claim card that quotes the paper (Sec. 5.2 and App. G say goals and obstacles are both edge-oriented at test time) and a paper/code-difference bullet; the pre-registered scale text and the card are left as written | `ec026f8`, `7dfc453`, `7dd03c4`, `745d709` |
| 2.3 Table 6 and Figure 8 | Reworded: the released checkpoint's cost is compared with Table 6 (0.920 ± 0.034; ours about 3 combined SE above, pooled) as well as Figure 1, and Figure 8's disagreement with Figure 1 is stated; checked in the arXiv v2 PDF | `ec026f8` |
| 2.4 paper/code differences | Listed: cost budget per context, not per inner episode (Algorithm 2 line 3); critics aggregated by `mean`, not max (line 13) | `ec026f8` |
| 2.5 validation returns | Added: the validation return every 10 epochs from both training logs, with the command; no gap opens in Q-B's favour | `ec026f8` |
| 2.6 "direction of the claim" | Reworded: at 4.3 % of training Q-Barrier trades return for cost, not the claimed joint gain; verdict *inconclusive* for the 3,000-epoch claim. The cheaper decisive test (SCARED alone to epoch 2,100, about $560) is costed as a next step, not run | `ec026f8` |

The same session also applied the items of a quality check of the repo and the Hub (3 Dec): the 2605.27946
settings table, page and Space fixes, run-log links and dataset card, and a `hub:<path>` checkpoint spec for
2605.25267 with a pinned dataset revision and SHA-256 check, tested on Modal (the Hub SCARED checkpoint gives the
same summary as its Volume copy).
