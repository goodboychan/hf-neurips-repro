# Task: a "try this" guide on the 2509.23209 one-screen explainer

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`,
`papers/2509.23209-cv-icrl/README.md`, `tasks/explainer_onescreen_task.md` and the current explainer
(`papers/2509.23209-cv-icrl/explainer/`: `index.html`, `app.js`, `note.js`, `space_card.md`, `walkthrough.html`;
`scripts/build_explainer.py`, `scripts/check_explainer.py`, `scripts/check_explainer_browser.py`) before doing
anything. Write every message, file and commit in English: the session trace is published as it is.

## Why

The explainer entry is judged on "the UX and how well it explains". The page has one control row (task, how the
note is written, run) and three panels, but a first-time reader is not told what to try. A short guided path,
where each step sets the controls and the panels show the result, turns the page into a three-click argument:

1. **zero**: the note is replaced by 0, and the score collapses (SimpleCrossingS9N3: 0.942 under normal, 0.079 under
   zero in our runs; paper 0.090);
2. **held high**: the note never updates but starts high, and the score is back at normal (0.950);
3. the third panel: what matters is the **level** of the note, not that it updates.

The numbers above are from `papers/2509.23209-cv-icrl/README.md`; on the page they must come from the result files
through the build script, like every other number there.

## Steps

1. **Design first** and show the user a sketch (text or screenshot) before building: where the guide sits, the exact
   wording of each step, and what each click sets. One short line or a row of three step buttons is the target. Each
   step button sets the controls (and, if useful, highlights the panel that answers it); the reader can still use the
   controls freely afterwards.
2. **Fit.** The page must stay within the one-screen limits: `scrollHeight` at most about 1.15 x 768 at 1366 x 768
   (now 825 px, so about 58 px to spare) and at most about 2 screens at 390 x 844 (now 1633 px, about 55 px to spare),
   no sideways scroll, in every control state. If the guide does not fit, shorten other text you wrote; do not shrink
   fonts below their current sizes.
3. **Numbers and checks.** Every number in the guide comes from the build data. Extend `check_explainer.py` so the
   guide's statements are checked like the page's other statements, and `check_explainer_browser.py` so each step
   button is clicked and the resulting control state and visible numbers are verified. Commit the logs.
4. **Space card.** Update only the parts you wrote (what the page shows, files, limits). **The section "Why I chose
   this concept" is the user's text: do not edit it.** If the user's section no longer matches the page, tell the user
   and let the user decide.
5. **Optional user test.** The user may show the page to someone outside the field for five minutes and tell you
   where they got stuck. Apply only changes the user asks for.
6. Rebuild, check locally (1366 x 768 and 390 x 844: height in all control states, sideways scroll, step buttons,
   console errors), ask before uploading, then check the live Space the same way.

## Rules

- Do not change the 2509 verdict, results or README text beyond the explainer description. Keep `walkthrough.html`,
  `<base target="_blank">`, the shared-ui style block and the repro-nav footer. No outside scripts, no tracking.
- The coordinator edits the top `README.md`. Leave out `papers/2603.20103-fb-spectral-alignment/`. Stage only your own
  paths (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** each upload to the Space and before pushing to GitHub; list every commit a push would send,
  as its own step before pushing.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

The guide's wording and what each step sets, the measured heights, the check output, commits, every upload (repo,
commit id), the live check, and anything left out with the reason.
