# Task: rebuild the 2605.05755 workflow app as a gr.Workflow (org card v20 rules)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`,
`papers/2605.05755-icrl-transformer-theory/README.md` and the current app
(`papers/2605.05755-icrl-transformer-theory/workflow_app/`: `app.py`, `core.py`, `test_app.py`, the Space card)
before doing anything. Write every message, file and commit in English: the session trace is published as it is.

## Why

Org card v20 (2026-12-04) defines the *Workflow app* entry as: "A public gr.Workflow Space with pinned requirements
that runs the paper's method side by side with earlier work on the same input, or connects it to another model to
make something new. We look mostly at the creativity and design of the pipeline, less at the UI. The README has a
section written by you on why you built this workflow and why it helps the ML community." Our Space
`Neurips-2026-MLIntern-Repro/neurips26-workflow-app-icrl-2605.05755` is a `gr.Blocks` app, so it does not qualify as
it is. Its content does: the trained transformer next to the classical SARSA / actor-critic update it implements, on
the same task, plus the learned blocks against the construction.

## Steps

1. **Learn `gr.Workflow` first.** Read its source and docs in the pinned Gradio (6.33.0, as in our requirements):
   the graph format, how Python functions are bound as nodes (`bind=`), which values and files pass between nodes,
   how plots and images are shown, and limits. Then read the organisers' example
   `Neurips-2026-MLIntern-Repro/neurips26-workflow-video-dubber` (`app.py`, `workflow.json`, card) for structure. It
   is another participant's work: use it to learn the API, do not copy its text.
2. **Design the graph** and show it to the user before building. A possible shape: inputs (algorithm, training
   budget K, training seed, task seed) → load the checkpoint → three branches on the same sampled task: the trained
   transformer in context, the classical teacher update, and value iteration and a random policy as references →
   one node that plots return against in-context update for all of them; a second path from the checkpoint → the
   learned blocks P12 and V̄21 next to `theoretical_matrices`, with signed and absolute cosines and the sign note.
   Reuse `core.py`; keep the computations unchanged.
3. **Correctness.** `test_app.py` keeps passing, and add checks that each bound node gives the same numbers as the
   current functions at the committed settings (closed-loop evaluation and the cosines in `results/ours.json`).
   Commit the test log. Report any mismatch.
4. **Speed.** Each run should finish in about 10 s on the free CPU Space where it can; the actor-critic run took
   20-25 s before. Measure on the live Space and report.
5. **Space card.** You write what is compared, where the numbers come from (dataset revision, SHA-256, author
   commit), what the app does not show, and the files. Leave a section headed `## Why I built this workflow` with
   the placeholder comment `<!-- written by the user: why this workflow, and why it helps the ML community -->` and
   nothing else. **Do not draft, suggest or edit that section's wording.** Ask the user for the text and insert it
   verbatim. You may point out a factual mistake in it; the user decides. Do not upload a card without it. Keep the
   tags (`gradio-workflow` included) and pin every package.
6. **Update in place**: same Space id, so existing links keep working. Check the live app in a headless browser at
   1366 px (and that it loads at 390 px): the graph renders, one run of each branch completes, no console errors.

## Rules

- No Modal, no GPU, no training. Keep the license headers of the copied author files and the root `LICENSE` note.
- Edit only `workflow_app/` and, if the link text changes, the 2605.05755 README and `hub/index.html` (keep the
  shared-ui style block, `<base target="_blank">` and the repro-nav footer). The coordinator edits the top
  `README.md`. Leave out `papers/2603.20103-fb-spectral-alignment/` and the Harbor folder (another session is
  running agent trials there). Stage only your own paths (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** each upload and before pushing to GitHub.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

The graph (nodes and edges), what `gr.Workflow` could not express and how you handled it, the test result, the
measured run times, commits, every upload (repo, commit id), the live check, and anything left out with the reason.
