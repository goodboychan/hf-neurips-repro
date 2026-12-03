# Task: Gradio workflow app for 2605.05755 (the transformer next to the algorithm it implements)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md` and
`papers/2605.05755-icrl-transformer-theory/README.md` before doing anything. Write every message, file and commit in
English: the session trace is published as it is.

## Why

The hackathon's *Best workflow app* category asks for "a Gradio workflow app that compares the paper with earlier
work side by side, or connects it to another related model". The 2605.05755 paper claims that a trained one-layer
linear-attention transformer implements in-context SARSA and actor-critic: its learned blocks match a construction
of those classical updates. The earlier work is therefore the classical algorithm itself. An app can run both on the
same task and show where they agree: the returns over in-context updates, and the learned blocks against the
construction. This is a demonstration of the reproduction, not a new experiment; verdicts and numbers stay as they
are.

## Inputs

- Our trained checkpoints: Hub dataset `chans/transformer-icrl-table1-repro` (`{sarsa,ac}_seed{0..4}/checkpoint_{100,500,1000,5000}.pt`,
  closed-loop evaluation files `*_checkpoint_5000_control.{npz,json}`). Download at a pinned dataset revision and
  check SHA-256 (list the hashes in the app, as `papers/2605.25267-q-barrier-safe-icrl/modal_app.py` does with
  `HUB_SHA256`).
- The authors' code at the commit pinned in the paper README (`external/author-code/`: `model.py` has
  `teacher_update`, `theoretical_matrices`, `Transformer`; `evaluate.py` has `paper_rollout`, `advance`,
  `value_iteration`, `evaluate`, `evaluate_cliff`; `environments.py` has `random_task`, `CliffWalkTask`). Read them
  first. If you copy author files into the app, keep their license header, and add them to the note at the end of
  the root `LICENSE` (the list of files that keep their authors' licenses).

## What the app shows

1. **Returns side by side.** The user picks the algorithm (SARSA or actor-critic), the training budget K (100, 500,
   1000, 5000), the training seed (0-4) and a task seed (a random tabular MDP with the paper's settings; CliffWalk too
   if `evaluate_cliff` makes that straightforward). The app runs the trained transformer in context and the classical
   teacher update on the same task and rollouts, and plots return against in-context update with the oracle (value
   iteration) and a random policy for reference.
2. **Learned blocks against the construction.** Heatmaps of the learned effective blocks (P12, V21) next to
   `theoretical_matrices`, with the signed and absolute cosine, and one sentence on the sign branch (cos = -1 is the
   same operator; the README explains it). Moving K from 100 to 5000 should show the blocks converge.
3. **Where the numbers come from**, in the app: the checkpoint file and dataset revision, the author commit, and a
   link to the Space page and the README.

## Rules

- **Correctness first.** Write a test (`workflow_app/test_app.py`) that runs the app's own functions at the setting
  of a committed closed-loop evaluation (same task seeds and rollout settings) and compares with the committed
  `*_checkpoint_5000_control` numbers and with the committed cosines in `results/ours.json`. Commit its output log.
  Report any mismatch instead of working around it.
- Each interaction should finish in about 10 s or less on the free CPU Space (2 vCPU); load checkpoints once at
  start-up; precompute only what the committed files already contain.
- Files go in `papers/2605.05755-icrl-transformer-theory/workflow_app/` (app, pinned `requirements.txt`, Space card,
  staging script modelled on the paper's `scripts/stage_space.sh` with its private-string check, test). Pin the
  Gradio version and every package.
- No Modal, no GPU (the FB session uses the local GPU), no training. **Leave out**
  `papers/2603.20103-fb-spectral-alignment/`. Other sessions share this working tree: edit only the files named
  here, stage only them (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** creating the Space, before each upload and before pushing to GitHub. Space id:
  `Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755`, `sdk: gradio`, free CPU hardware. Card front
  matter: `license: mit`, tags `neurips2026-repro`, `paper-2605.05755`, `gradio-workflow`, `reinforcement-learning`,
  a `short_description`. The card says what is compared, where the numbers come from and what the app does not show.
- After upload, check the live app in a headless browser at 390 px and 1366 px: it loads, one run of each view
  completes, no console errors. Use the same browser setup as earlier sessions.
- When the app works, add one link to it on the 2605.05755 page (`hub/index.html`: the link strip under the title
  and *Files and links*; keep the shared-ui style block, `<base target="_blank">` and the repro-nav footer) and in the
  paper README, and re-upload the 2605.05755 Space after asking. Do not edit the top `README.md` or other papers.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

What the app does, the test result, commits, every upload (repo, commit id), the live check, and anything left out
with the reason.
