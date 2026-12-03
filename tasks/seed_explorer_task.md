# Task: Gradio seed explorer for the 2605.27946 falsification

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md` and
`papers/2605.27946-synthetic-gradients-bandit/README.md` before doing anything. Write every message, file and commit
in English: the session trace is published as it is.

## Why

The 2605.27946 entry (Best falsification) argues that the paper's Table 4 reward gap cannot be explained by which 3
seeds were run: over 40 seeds of the official code, none of the 9,880 three-seed subsets reaches the paper's gap at
all four steps 400-1000, and the claim's own check holds in about 2.7 % of them. The page shows this as a static
figure. An app lets a reader try it: pick 3 seeds (or more) and an SG learning rate, and see what the paper would have
reported, whether the claim's check passes, and where that subset sits among all subsets. It adds no new runs.

## Inputs (committed)

- `results/modal/seeds_cpu2/analysis/runs_long.csv` (40 seeds: backprop and sg_same at five SG lrs, reward and MSE
  at steps 1, 200, ..., 1000), `gaps_all_seeds.csv`, `primary_test.csv`, `subsets.json`;
- `results/modal/seeds_cpu2_plr3e-3/analysis/` (the open lead, sg_same at policy lr 3e-3), as an optional switch;
- the paper's Table 4 values and the claim's rule as coded in `scripts/analysis_seeds.py`. Reuse its functions for
  every definition (gap, combined SEM, the claim's check, SG lr selection on the same seeds) instead of rewriting them,
  so the app and the README cannot disagree.

## What the app shows

1. **Your seeds.** The user picks seeds (default 3; allow more) and an SG lr, or "pick the SG lr on these seeds" (the
   selection the authors' sweep summariser makes). The app shows the backprop and sgprop rows a paper would print for
   those seeds (mean ± SEM at steps 200-1000), the gap next to the paper's, and the claim's own check step by step.
2. **Among all subsets.** For 3 seeds: the distribution of the gap over all 9,880 subsets at the chosen step, with the
   paper's gap and the chosen subset marked, and the share of subsets that pass the claim's check or reach the paper's
   gap at every step 400-1000. A button that finds the subset closest to the paper's numbers.
3. **The held-out test.** The pre-registered result (SG lr chosen on seeds 0-9, gap on seeds 10-39 with 95%
   t-intervals) as a fixed reference panel, with a link to the README section.

## Rules

- **Correctness first.** Write `explorer/test_explorer.py`: the app's subset statistics over all 9,880 subsets must
  equal `subsets.json`, and its held-out panel must equal `primary_test.csv`. Commit its output log. Report any
  mismatch.
- Each interaction should finish in a few seconds on the free CPU Space; precompute the subset table once at start-up
  from the committed CSV (not from a new file you write by hand).
- Files go in `papers/2605.27946-synthetic-gradients-bandit/explorer/` (app, pinned `requirements.txt`, Space card,
  staging script with the private-string check of `scripts/stage_space.sh`, test). Pin the Gradio version and every
  package.
- **Do not edit** the 2605.27946 `README.md`, `hub/index.html`, `scripts/` or results: another session is changing
  the README and page now (`tasks/mse_metric_task.md`). The coordinator adds the links when both sessions are done.
  Give the link text in your report.
- No Modal, no GPU, no training. **Leave out** `papers/2603.20103-fb-spectral-alignment/`. Stage only your own files
  (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** creating the Space, before each upload and before pushing to GitHub. Space id:
  `Neurips-2026-MLIntern-Repro/neurips26-falsify-explorer-2605.27946`, `sdk: gradio`, free CPU hardware. Card:
  `license: mit`, tags `neurips2026-repro`, `paper-2605.27946`, `falsification`, `gradio`, a `short_description`;
  the card says where the numbers come from and that the app runs no training.
- After upload, check the live app in a headless browser at 390 px and 1366 px: it loads, each panel updates, no
  console errors. Use the same browser setup as earlier sessions.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

What the app does, the test result, commits, every upload (repo, commit id), the live check, the link text for the
coordinator, and anything left out with the reason.
