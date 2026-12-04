# Task: add the constructed transformer to the 2605.05755 workflow app

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`,
`papers/2605.05755-icrl-transformer-theory/README.md`, `tasks/gr_workflow_task.md` and the current app
(`papers/2605.05755-icrl-transformer-theory/workflow_app/`: `app.py`, `core.py`, `build_workflow.py`, `workflow.json`,
`test_app.py`, the Space card) before doing anything. Write every message, file and commit in English: the session
trace is published as it is.

## Why

The workflow app entry is judged "mostly at the creativity and design of the pipeline". The app runs the trained
transformer next to the classical SARSA / actor-critic update, value iteration and a random policy, and compares the
learned blocks P12 and V̄21 with the construction. The paper's theorem is about the construction itself: a one-layer
linear-attention transformer whose weights are the paper's P* and V* carries out the classical update. The app
compares the learned weights with these matrices, but never runs a transformer built from them. Adding that branch
lets a reader see the theorem at work ("constructed = classical update exactly; learned ≈ constructed") on the same
sampled MDP.

## Steps

1. **Check that it works before designing.** The author code has what is needed: `model.theoretical_matrices(algorithm,
   d, m, alpha, beta)` returns P* and V* (zeros for the unconstrained entries), and `model.Transformer(algorithm, d, m)`
   holds one head's `P[0]`, `V[0]` as parameters. Build a transformer with `P[0] = P*` and `V[0] = V*` from the
   checkpoint's own config (no training, no change to author files), and measure on many prompts how far its
   `predict` is from `model.teacher_update` (max absolute and relative difference, float32 and float64). Report the
   numbers. If they do not agree to rounding, stop and report; do not tune anything to make them agree.
2. **Design** the change and show it to the user before building: a "Constructed transformer" node that takes the
   config and the sampled task and runs in context through the same code path as the learned model; its curve on the
   same returns plot (its own colour and legend entry); one line in the results table; and in the blocks view, the
   constructed pair next to the learned pair. For actor-critic, say plainly which start policy each branch uses (the
   teacher branch starts from the learned transformer's policy, as now). Optional, only if time allows and it stays
   honest: an ablation node that zeroes the learned P12 block and shows what happens to in-context learning.
3. **Correctness.** `test_app.py` keeps passing; add a test that the constructed transformer's one-step update equals
   `teacher_update` within the measured tolerance over at least 1000 committed test prompts, and that the existing
   node checks are unchanged. Commit the test log.
4. **Speed.** Measure on the live Space. SARSA should stay near 10 s. Report actor-critic honestly; if the new branch
   adds more than about 10 s, propose options to the user (for example computing the constructed branch only for the
   one-step check) instead of choosing silently.
5. **Space card.** Update the parts you wrote (what is compared, files, limits). **The section "Why I built this
   workflow" is the user's text: do not edit it.** It says the model runs "in 3 ways side-by-side"; tell the user that
   the app now has a fourth branch and let the user decide whether to change the text.
6. **Update in place** (same Space id), then check the live app as before: the graph renders, one run of each
   branch in both algorithms completes, 390 px loads, no console errors from the app.

## Rules

- No Modal, no GPU, no training. Do not change author files; keep their license headers and the root `LICENSE` note.
- Edit only `workflow_app/` and, if the description changes, one line in the 2605.05755 README and `hub/index.html`
  (keep the shared-ui style block, `<base target="_blank">` and the repro-nav footer). The coordinator edits the top
  `README.md`. Leave out `papers/2603.20103-fb-spectral-alignment/` and the Harbor folder. Stage only your own paths
  (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** each upload and before pushing to GitHub; list every commit a push would send, as its own
  step before pushing.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

The measured agreement (step 1), the graph change (nodes and edges), the test result, the measured run times,
commits, every upload (repo, commit id), the live check, and anything left out with the reason.
