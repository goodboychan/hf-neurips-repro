# Task: clean-room re-run on a fresh x86 machine

Judges re-run submitted code and compare the result with the paper. This task checks, on a fresh x86 Linux
VM with nothing preinstalled, that three finished reproductions in this repo re-run from their own
instructions and give the numbers we report. It is for an agent running on a cloud VM (8 vCPU, 16 GiB).

## Rules

- Public resources only: this repo (https://github.com/goodboychan/hf-neurips-repro), the author repos,
  public Hugging Face datasets, PyPI and the PyTorch wheel index. No logins, tokens, Modal, uploads, pushes,
  pull requests or issues.
- Follow each paper folder's README and run script. If an instruction is missing or wrong, make the smallest
  fix that lets the run continue, and record exactly what you changed and why. Do not edit results to match.
- Pinned versions: install each folder's `env/requirements.txt` in its own virtual environment before running
  (a run script that installs unpinned packages is a finding; note it).
- Record for the report: `uname -a`, CPU model (`lscpu`), Python version and `pip freeze` of each environment.
- Total VM time under 4 hours. Write everything in English, and put no personal details in any file.

## Runs

1. **2508.18741** (`papers/2508.18741-soft-brm-statistical-complexity/`): run `run_reproduction.sh` in an empty
   directory (about 50 min on 8 vCPU). Compare the produced `seed0/summary.json` and `seed1/summary.json` with
   the folder's `results/seed0/` and `results/seed1/` files: largest absolute difference per table, and the
   fitted slopes and intervals next to ours.
2. **2605.05755** (`papers/2605.05755-icrl-transformer-theory/`): `python run_all.py --workers 8` (about
   60-75 min on 8 vCPU; it needs Python 3.12, see the script header). Compare with `results/ours.json`: cosines
   and scale factors per seed, algorithm and K, largest absolute difference.
3. **2605.27946** (`papers/2605.27946-synthetic-gradients-bandit/`), CPU parity of two runs: clone
   `jackyzyb/sgprop` at `fb5c6e6`, install `env/requirements.txt` (with the pinned `torch==2.5.1+cu121`
   wheels; they run on a CPU-only machine), and run `exp-mnist-bandit/ablations/mse/train.py` with the Table 4
   sweep arguments (see `COMMON` and the run specs in `modal_app.py`) with `OMP_NUM_THREADS=2
   MKL_NUM_THREADS=2`:
   - backprop, seed 0
   - sg_same, `--sg-lr 3e-5 --same-batch-sg-steps 2`, seed 0

   Compare reward and gradient MSE at steps 200-1000 in each `evaluations.csv` with the rows of
   `results/modal/seeds_cpu2/analysis/runs_long.csv` for the same variant, SG lr and seed. Other x86 CPU
   containers agreed with these to about 1e-7; report the largest difference you get.

## Report

Print a report at the end (and save it as `cleanroom_report.md` on the VM): for each run, the commands, wall
time, every deviation from the written instructions, the comparison numbers, and one line: "re-runs as
documented", "re-runs after the fixes listed", or "does not re-run". Then stop the VM.
