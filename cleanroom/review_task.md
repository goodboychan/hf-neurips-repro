# Task: independent review of two verdicts (2605.27946 falsified, 2605.25267 inconclusive)

This task is for an agent that has not worked on this repo before, running on a cloud VM (8 vCPU, 16 GiB is
enough). Two papers in https://github.com/goodboychan/hf-neurips-repro have verdicts that a single bug in our
own pipeline could change. Your job is to look for such a bug, as a reviewer, not to redo the work. In another
hackathon entry, a review like this found a step-size bug and a padding bug, and the verdict changed. Assume
our work can be wrong.

## Rules

- **Public resources only:** this repo, the author repos at the commits pinned in each paper README, the
  papers on arXiv, PyPI and the PyTorch wheel index.
- **Never:** logins, tokens, Modal, uploads, pushes, pull requests, issues or comments anywhere.
- **Do not edit the repo.** Write your findings to `review_report.md` on the VM and print the report at the end.
- **Total VM time under 3 hours.** Prefer reading and small CPU checks to long runs. Stop the VM at the end.
- **Write in English** and put no personal details in any file.

## What to review

### 1. 2605.27946, Table 4 (verdict: falsified, reward part)

Folder: `papers/2605.27946-synthetic-gradients-bandit/`.
- **Read:**
  - the README (claim, "Modal rerun and 40 seeds", "The kind of problem");
  - `modal_app.py` (the run specs and `COMMON` arguments);
  - `scripts/analysis_seeds.py` (the pre-registered 40-seed test);
  - `scripts/aggregate.py`;
  - the author code at `jackyzyb/sgprop@fb5c6e6` (`exp-mnist-bandit/ablations/mse/train.py`);
  - the paper's Table 4, its text and its appendix settings.
- **Check:**
  - **Settings against the paper:** do our runs use the paper's Table 4 settings, as passed to `train.py`?
    Settings: learning rates, λ, batch, steps, noise, entropy coefficient, network, evaluation protocol.
  - **What is compared:** do we compare the same quantity as the table (clean evaluation reward, steps
    200-1000) at the same checkpoints, with the same averaging?
  - **SG learning rate:** we picked it on seeds 0-9 and tested on seeds 10-39. Could that choice, or the
    variant name `sg_same`, differ from what the paper calls sgprop?
  - **Wiring:** is any seed, step index or variant mixed up? Spot-check a few rows of
    `results/modal/seeds_cpu2/analysis/runs_long.csv` against the per-run `evaluations.csv` files they come
    from.
  - **Cheap CPU check:** if it helps, re-run one or two runs on CPU, for example backprop and sg_same at
    lr 3e-5, seed 0, with `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`. Compare with the committed rows.
    `scripts/cpu_parity.sh` does exactly this; the clean-room re-run (`cleanroom/cleanroom_report.md`, run 3)
    already found these two runs within 3.05e-8 of the committed rows, so spend the time on other checks.

### 2. 2605.25267, Q-Barrier (verdict: inconclusive, 130 of 3,000 epochs, one seed)

Folder: `papers/2605.25267-q-barrier-safe-icrl/`.
- **Read:**
  - the README (claim, falsification rule, *Deviations*, *Verdict*);
  - `run.sh`, `modal_app.py` and `scripts/`;
  - the pinned author code.
- **Check:**
  - **Is the reduced run faithful at its scale?** Look at the configuration, the shield on or off, the
    evaluation tasks, and any OOD split.
  - **Is the "inconclusive" wording right,** or does the evidence at 130 epochs already support a stronger
    or weaker statement?
  - **A cheaper decisive test:** is there a test that would settle the claim at a smaller cost than the full
    3,000 epochs? Describe it; do not run it.

## Report

For each paper, list every issue you found, with:
- file and line;
- what is wrong;
- severity: changes the verdict / changes a number / wording only;
- evidence: a command and its output.

Then give one line: "verdict stands", "verdict stands with these changes", or "verdict should change". Also
list what you checked and found fine, so we know what was covered.
