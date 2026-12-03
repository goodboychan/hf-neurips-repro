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

## 2. Independent review of two verdicts (next)

[`review_task.md`](review_task.md): look for a bug in our own pipeline that could change the 2605.27946
(falsified) or 2605.25267 (inconclusive) verdict, as a reviewer.
