# Task: one UI and figure pass over the paper pages and the explainer

For a new Claude Code session, started **after** the sessions of [`review_fixes_task.md`](review_fixes_task.md)
and [`polish_task.md`](polish_task.md) have finished (both edit these pages). Read `CLAUDE.md`, `README.md` and
the five paper READMEs before doing anything. Write every message, file and commit in English: the session trace
is published as it is.

A second quality check on 3 Dec (by another model) looked at the rendered pages and figures. The coordinator
checked the items below against the files; items that were already done (the 2605.05755 and 2508.18741 figures)
or not worth the churn are left out. Nothing is re-run: verdicts and numbers stay as they are.

## Rules

- **Scope:** `hub/index.html` of 2605.05755, 2605.25267, 2509.23209, 2605.27946 and 2508.18741; the figure
  scripts named below and their outputs; `papers/2509.23209-cv-icrl/explainer/`; the matching Spaces.
- **Leave out** `papers/2603.20103-fb-spectral-alignment/` (its session may still be running). Stage only the
  files you changed (`git add <paths>`, never `git add -A` or `git commit -a`).
- No Modal, no GPU, no long runs. Plots from committed results take seconds on the CPU; that is fine.
- Do the same thing the same way on every page: one CSS block, copied verbatim, so the five pages match.
- **Ask the user before** uploading to any Space and before pushing to GitHub. After each upload check the
  page live at 390 px (no sideways scroll) and 1366 px. Pages keep `<base target="_blank">` and the
  `<!-- repro-nav -->` footer.
- Do not re-layout the 2605.27946 summary box: it was shortened during the judging polish.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **Shared page style** (all five pages).
   - Verdict boxes take the colour of the verdict: verified green, falsified red, inconclusive amber. Two are
     wrong now: 2509.23209 (verified) uses the amber box, and the "Updated verdict ... FALSIFIED" box in the
     2605.27946 history section has an inline green override.
   - Tables: `font-variant-numeric: tabular-nums`, and numeric columns right-aligned where a table is mostly
     numbers (a class on those cells, not a global rule that also moves text columns).
   - `body` gets `background:#fff` on every page.
   - Optional, all pages or none: limit running text (`p`, `li` outside the two-column boxes) to about 76ch
     while tables and figures keep the full width; a one-line strip under the `h1` with links to the paper's
     other artifacts that exist (Harbor task, explainer, open checkpoints, clean-room re-run, independent
     review, Modal re-run).
2. **Figures** (each one keeps its script; write SVG and use the SVG on the page).
   - 2605.25267 `scripts/plot_summary.py`: in the two lower panels the paper's point uses the same filled
     circle as "per task, ± 1 SEM over the 100 tasks", but it is a Figure 1 mean without an interval; give it
     its own marker and legend entry. Move "claim card: a gain under about 0.1 falsifies" and "claim card: cost
     must be lower (below 0)" off the lines they sit on. The page loads the PNG; switch to the SVG that exists.
   - 2605.25267, optional: the "Which test goals each agent reaches" map is an ASCII `<pre>` block. Draw it as a
     small SVG figure (SCARED, Q-B shield on, Q-B shield off; start cell marked) from the committed data it
     comes from (find which file first).
   - 2605.27946 `scripts/plot_gap.py`: put the paper's own uncertainty on the orange points, the SEM of the
     difference from Table 4's per-arm SEMs, computed the way the README's text on the paper's SEMs does it
     (review item 1.3); say so in the caption. Optional: a small panel with the step-1000 gradient-MSE ratio,
     the part of the claim that replicates.
   - 2509.23209 `scripts/plot_results.py`, `aer_by_arm`: the ± SD whiskers are cut at 0 (`ylim(0, 1.15)`) for
     the `zero` arm. Show the 20 stream values as dots over the bars instead of symmetric whiskers, add value
     labels to the paper bars, and write SVG. `token_traces`: the training-range band is faint; add a labelled
     line at the training-data maximum. Find out what the dip at step 1 is before labelling it.
3. **Explainer** (`papers/2509.23209-cv-icrl/explainer/`, the Best Explainer entry).
   - The value-token chart (`#c-token`) and the episode chart (`#c-ep`) share the move axis: link the hover so
     one position shows in both.
   - When an intervention arm (zero, frozen, frozen_final) is shown, keep the same run's `normal` curve as a
     faint dashed line.
   - Label the two MiniGrid start images (agent, view cone, and in BlockedUnlockPickup the ball, key, door and
     box in the order the agent needs them).
   - Include `frozen_final` in the bar chart (`#c-bars`) if `data.json` has it.
   - Optional: a `frozen_final` rollout GIF with `scripts/render_episodes.py` on the CPU, only if it takes
     minutes; ask first.
   - Keyboard and touch must still work, and the page must not scroll sideways at 390 px.
4. **Report.** End with a list of what changed per item (done, or left with a reason), the commits and every
   upload (repo, commit id). The coordinator updates the top `README.md`.
