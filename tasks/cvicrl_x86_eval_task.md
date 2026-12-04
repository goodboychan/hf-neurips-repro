# Task: evaluate the 2509.23209 checkpoint on x86 with the judges' environment

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`, `cleanroom/README.md`,
`papers/2509.23209-cv-icrl/README.md` (*Environment*, *Timing*, *Decision rule*, *Results*, *Verdict*, *Re-running*),
`run.sh`, `env/setup.sh`, `scripts/aggregate.py`, `scripts/eval_frozen_at.py`, `hub/model_card.md`, and
`papers/2605.25267-q-barrier-safe-icrl/modal_app.py` as an example of a Modal app in this repo, before doing anything.
Write every message, file and commit in English: the session trace is published as it is.

## Why

Judges re-run submitted code on x86. 2605.05755, 2605.27946 and 2508.18741 were re-run on a fresh x86 machine and
gave our numbers (`cleanroom/README.md`); 2509.23209 was not. Its runs were made on the local aarch64 GPU with torch
2.7.1+cu128, while `env/setup.sh` gives x86 machines the authors' torch 2.6.0 (CUDA 12.4 wheel), a path that has
never been run. The full reproduction takes about 10 hours of GPU time, mostly training. The evaluation of our
published checkpoint (`chans/cvicrl-minigrid-seed0`, SHA-256 in the README) takes about one GPU hour, and it is
what decides the verdict. This task runs that evaluation on x86 in the judges' environment, checks the numbers
against ours, and leaves judges a short documented path to the verdict without retraining.

## What to compare, fixed before the run

Trajectories will probably not be bit-identical across GPU, CUDA and torch versions: one different sampled action
changes the rest of a stream. So write the comparison into the README (a short *x86 check* plan under
*Re-running*) and commit it **before** the x86 evaluation starts:

- **Exact:** the downloaded checkpoints' SHA-256; the write-back rule in every x86 trace (written token = max(0,
  running max of the raw prediction) under normal, 0 under zero, max(0, v̂_0) under frozen, the preset under
  frozen_final; `np.array_equal`, as `aggregate.py` checks).
- **Close:** the first raw prediction v̂_0 of each of the 20 streams (the model sees the same first observation
  and context on both machines) against our traces, with a float32-scale tolerance you state in advance.
- **Same conclusion:** the gate passes and all four cells give the same rule outcome as ours.
- **Within noise:** each arm's AER next to ours, with the difference set against a stated yardstick (the normal
  arm's torch-seed spread, ≤ 0.0015, and the standard error of the mean over 20 streams for the other arms).
  Say in advance which difference you would call a disagreement.

If the x86 trajectories turn out bit-identical to ours, say so; do not assume it either way.

## Steps

1. **Local preparation (no spending).** Make the evaluation start from our Hub checkpoint without the 22 GB training
   data: for example a `fetch` stage in `run.sh` that downloads `chans/cvicrl-minigrid-seed0` at a pinned revision
   into the place the eval stage reads, and fails if a SHA-256 differs; check what `aggregate.py` needs without
   `--data-root` (the training token range lines). Keep the default stages and the reported results unchanged. Test
   the chain locally with the smoke settings (`NUM_STEPS=200`, `LOCAL_GUARD=1`) and commit.
2. **Modal app and timing.** A Modal app (`modal_app.py` in the paper folder; top level imports only `modal` and the
   standard library, as CLAUDE.md says) whose image follows the public instructions on x86: Python 3.9.15,
   `env/setup.sh` (torch 2.6.0, CUDA 12.4 wheel), the author code at the pinned commit, our repo at a pinned commit.
   Use a GPU that CUDA 12.4 builds support (for example T4, L4 or A10G; not Blackwell). Run the authors' test suite
   (`pytest -q tests`, 62 passed locally) and one short timing arm. Write the measured time and a cost estimate for
   the full evaluation (2 tasks × 6 arms: normal, zero, frozen, normal with torch seeds 1 and 2, frozen_final, which
   needs the normal trace of the same task) into the README, then **ask the user** before the full run. Expected:
   a few dollars.
3. **The full x86 evaluation (after approval)** with the settings of the reported results (20 streams, 8,000 steps,
   epoch 15). Keep the x86 output separate from the reported results (for example `results/eval/seed0_x86/`,
   `results/seed0_x86/`), save the pip freeze, `nvidia-smi`, `lscpu` and the run logs (scrubbed), and the traces
   to the Hub dataset only if the user agrees.
4. **Compare** with a script that reads both result sets and prints the table from the plan above; commit its
   output. Add a short *x86 check* result to the README (*Re-running* or *Results*), one line to the model card
   (`hub/model_card.md` and its generator), and one line to the paper Space page `hub/index.html` (keep the
   shared-ui style block, `<base target="_blank">` and the repro-nav footer). Do not change the verdict, the
   reported numbers or the explainer.

## Rules

- **Ask the user before** any Modal spending (with the estimate), each upload (Hub dataset, model repo, Space) and
  before pushing to GitHub; list every commit a push would send, as its own step before pushing. Stop and ask if
  the spending passes the approved amount.
- No local GPU runs beyond the smoke test, and only through `LOCAL_GUARD=1` (CLAUDE.md, *Local GPU memory*). The FB
  session (`papers/2603.20103-fb-spectral-alignment/`) has the local GPU and priority until its last runs end
  (about 00:30 on 5 December, KST); do not start the smoke test before then unless `free -g` and `nvidia-smi` show
  room, and do not touch its files or units.
- Edit only `papers/2509.23209-cv-icrl/` (not `explainer/`). The coordinator edits the top `README.md`. Another
  session works on the 2605.05755 Harbor task and another on its workflow app: leave those folders alone. Stage only
  your own paths (`git add <paths>`, never `git add -A` or `git commit -a`).
- No tokens in the image or the logs; the Hub downloads are public. Scrub logs (`scripts/scrub_log.sh`) before
  committing them.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Timing

Aim to finish by 7 December. If x86 setup fails in a way that needs more than a small documented fix, stop and
report: a failure is itself a finding for the README.

## Report

The plan as committed (with its commit id), the setup result on x86 (tests, freeze), the measured time and cost,
the comparison table, what agreed exactly and what agreed within noise, every change to `run.sh` or other files,
commits, every upload (repo, commit id), and anything left out with the reason.
