# Task: reproduce Figure 4 of the FB spectral-alignment paper (2603.20103)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, this paper's `README.md` (claim,
falsification rule, pinned commit) and this file before doing anything. Write every message, file and
commit in English: the session trace is published as it is.

## Claim and runs

Continuous Four-Rooms (OGBench `rooms`, state observations, RBF encoder), FB with action repeat k = 10
reaches a mean return of about 0.87 against about 0.20 for k = 1 (gamma 0.95, d 100), and no k = 1 setting
with d in {25, 100, 400} or gamma in {0.9, 0.99, 0.999} gets above about 0.21 (Figure 4 a-c; values read off
the plot). Falsified if, with 5 seeds, k = 10 is not clearly above k = 1 (95% intervals overlap or the gap is
below about 0.3), or some k = 1 setting reaches a return comparable to k = 10.

Runs, in this order (5 seeds each, 1M training steps, the authors' launcher `scripts/run_experiments.sh`):

| Group | Settings | Runs |
|---|---|---|
| A, core | k = 1 and k = 10; gamma 0.95, d 100 | 10 |
| B, embedding size | k = 1; d 25 and 400; gamma 0.95 | 10 |
| C, discount | k = 1; gamma 0.9, 0.99, 0.999; d 100 | 15 |

The authors report about 12 h and 1.5 GB of RAM per run on one RTX 2080 Ti. All 35 runs on one GPU are the
expensive part of this paper, so timing decides the plan.

## Rules for this session

- Follow `CLAUDE.md`, in particular the local GPU memory rules (`tools/gpu_cap.py`, `systemd-run` units,
  `free -g`). The 2509.23209 (CV-ICRL) session may be training on the same GPU and holds about 40 GB of RAM;
  check what is running before you start anything long, and do not start the full sweep while CV-ICRL trains
  unless the user agrees.
- Ask the user before: long local runs (anything over about 30 min), any Modal or other paid compute,
  creating the Space or a Hub dataset, uploading, and pushing to GitHub.
- Do not publish this session's trace and do not build tools to export or rewrite it.
- `WANDB_MODE=disabled` (no account; the Bellman-error plots are not part of the claim).
- Commit as you go (paths of this paper only); ask before pushing.

## Steps

1. **Read.** Clone `erfi/spectral_alignment` at the pinned commit with its `third_party/ogbench` submodule
   into `external/`. Read `main.py`, `config/` (train, algorithm, `environment/rooms.yaml`),
   `spectral_alignment/algorithms/{base,fbrl}.py`, `environments/{ogbench_env,wrappers}.py`,
   `scripts/run_experiments.sh`, `scripts/evaluate_all_fbrl_models.py`, and how `scripts/visualize_FBRL.py`
   computes the plotted mean and the 95% interval (use the same rule in our tables). Note what is evaluated
   (`model_top_1.zip`, the best checkpoint by validation return, then 50 test episodes) and put the selection
   effect in the README.
2. **Environment.** `uv sync` from the authors' `uv.lock` (Python 3.10/3.11, torch 2.14.1; it has aarch64 and
   x86 wheels). Record `uv pip freeze`, the submodule commit and the GPU in `env/`.
3. **Timing.** One k = 1 and one k = 10 run for a few thousand steps, alone and then with several runs side by
   side on the GPU (for example 4 and 8), measuring steps per second, GPU and CPU use, and RAM per run. Write the
   projected wall time for groups A, B and C into the README and ask the user how to run them. If the full sweep
   would take more than about 3 days locally, say so: the user may rent an 8-GPU node for a few hours, so make
   `run.sh` able to start any subset of runs with a GPU index per run.
4. **Runs.** Group A first, then B, then C, each run in its own `systemd-run` unit with its own log, under the
   memory rules. Evaluate every finished run with `main.py mode=evaluate` on `model_top_1.zip` (50 episodes),
   also on `last_<step>.zip` as a check of the best-checkpoint selection.
5. **Analysis.** Per setting: mean return over 5 seeds with the authors' interval rule and a 95% t-interval,
   next to the values read off Figure 4. Apply the falsification rule above to group A as soon as it finishes,
   and report it to the user before B and C start.
6. **Write-up.** README: environment, deviations (hardware, anything not run), results tables, the rule and
   its outcome, verdict. One end-to-end `run.sh`, logs of every run (failed ones included), and a figure in the
   style of Figure 4. Then prepare the Space (`chans/neurips26-repro-2603.20103`) and a Hub dataset for the
   checkpoints and evaluation files, and ask the user before creating or uploading them.
