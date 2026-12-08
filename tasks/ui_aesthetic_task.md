# Task: one look-and-feel pass over the paper pages, the overview and the Space cards

For a new Claude Code session started in this repo. Write every message, file and commit in English: the session
trace is published as it is. Before doing anything, read:
- `CLAUDE.md` and `README.md` (*Next*: the overview page and the footer change of 8 Dec);
- `tasks/ui_pass_task.md` (the earlier UI pass: same rules, same pages);
- `tasks/overview_page_task.md` and `overview/` (`build_overview.py`, `check_overview.py`, `check_browser.py`,
  `data.json`, `index.html`);
- the six paper pages, `papers/*/hub/index.html` (2605.05755, 2605.25267, 2509.23209, 2603.20103, 2605.27946,
  2508.18741), their shared-ui CSS block, and each paper's staging script (`scripts/stage_hub.sh` or the paper's
  own), which shows how the page and the Space card are built.

## Why

The pages are correct, but they read like documents.
- The first screen of a paper page is the title, links and 40-character commit hashes; the verdict sits at the
  bottom of the first screen or below it.
- The overview and the explainer follow the reader's dark mode; the paper pages are always white.
- Text width varies within a page: quote and verdict boxes run about 140 characters a line, and the paragraphs
  under them stop at about 600 px.
- On the overview, each row ends in a run of six to nine underlined links.
- The Space cards (seen in the collection and on the org page) do not follow one colour rule.

Change the look only. Every number, verdict and sentence stays as it is.

## What to change

1. **Answer first** (six paper pages).
   - Right under the title, add the verdict badge and the same headline line as on the overview (paper against
     ours), from `overview/data.json`, so the two pages cannot disagree.
   - Move the provenance (arXiv section, pinned author commit, data commit, agent, compute) below it in a
     smaller line. Show commit hashes as 7 characters, with the full hash in the link and in a `title`
     attribute.
   - 2508.18741 (reserve) is not on the overview: give it the badge and the layout, without a headline line.
2. **Dark mode** (shared-ui block, all six pages).
   - Use `prefers-color-scheme: dark` for text, background, links, tables, code, the quote, and the verdict boxes
     (verified green, falsified red, inconclusive amber, kept recognisable).
   - Figures (PNG and SVG with white backgrounds) sit on a light card in dark mode so they stay readable.
   - Text contrast at least WCAG AA in both modes.
   - The shared-ui block stays one block, copied verbatim into every page.
3. **Text width and spacing** (shared-ui block).
   - Prose and boxes at one measure, about 70-80 characters. Tables and figures may be wider.
   - Line height about 1.6, with even spacing between sections.
   - The verdict box may become a neutral card with a coloured left border and the badge, if that reads better
     in both modes.
4. **Overview: a small figure per row.**
   - Next to each headline line, draw an inline SVG of paper against ours, with the intervals the line gives,
     drawn from `data.json`.
   - Use an honest scale: no cut axis that inflates a gap, and a zero line where a difference is shown.
   - Where a figure adds nothing (for example 2605.05755: 1.000 against 0.9999924), leave it out and say why in
     the report.
   - Colours: paper orange, ours blue, as in the 2605.27946 figure. Each SVG gets an `aria-label` with its
     numbers, and the numbers stay in the text.
   - Make the counts at the top (5 / 3 / 1 / 1) larger number tiles.
5. **Overview: links as chips.** Turn the link runs into small buttons in a fixed order: Logbook (paper Space),
   Data, Trace, then the apps. Secondary links (code, extra traces) go in a muted style. Keep every link.
6. **Space cards: one colour rule.** In the front matter of each card:
   - verified: ✅, `colorFrom: green`, `colorTo: blue`;
   - falsified: ❌, `red` to `pink`;
   - inconclusive: ⚖️, `yellow` to `gray`;
   - overview: 🗂️; the Trackio card (`dashboard/space/README.md`): add colours.

   Change these in the staging scripts or card sources too, so a rebuild keeps them. Upload each card as a patch
   of the live README: front matter only.

## Rules

- **The text must not change.**
  - Write `scripts/ui_text_check.py` at the repo root (or under `overview/`). For every page, it extracts the
    visible text before and after your change and compares them, so that only these changes remain:
    - the added badge and headline line;
    - the shortened hashes;
    - the chip labels on the overview.
  - Every number in the old text must still appear the same number of times.
  - `overview/check_overview.py` must still pass.
  - Commit both logs.
- **Pilot first.**
  - Do 2605.27946 (the longest page) and the overview first.
  - Show the user before/after screenshots in light and dark mode at 390 px and 1366 px. Save them under
    `local/` and do not commit them.
  - Then do the other five pages after the user agrees.
- **Browser checks** (the setup earlier sessions used):
  - 390 px with no sideways scroll, and 1366 px;
  - light and dark mode;
  - no console errors;
  - locally before each upload, and live after it.
- **Uploads.**
  - Build each page the way its staging script does (for example the `__DATASET__` substitution).
  - Diff against the live Space: only your changes may differ. If the live page is behind the repo in some other
    way, stop and report it.
  - Upload with `parent_commit` and read the files back.
- **Do not touch:**
  - the explainer (`papers/2509.23209-cv-icrl/explainer/`), the Gradio apps and the Trackio dashboard itself
    (only its card's front matter);
  - figures, results, logs and README prose;
  - the `<!-- repro-nav -->` footer text and `<base target="_blank">`.

  Stage only your own paths (`git add <paths>`, never `git add -A`). No GPU, no Modal.
- **Ask the user before:**
  - going past the pilot;
  - each upload. One question may cover a batch of Spaces if it lists them;
  - pushing to GitHub. List every commit a push would send, as its own step, right before pushing.
- **Do not publish this session's trace**, and do not build tools to export or rewrite it.

## Report

- what changed on each page;
- the text-check and `check_overview.py` results;
- the browser checks: local and live, light and dark, 390 and 1366 px;
- every upload: Space and commit id;
- the git commits;
- anything left out, with the reason. That includes any overview row without a figure.
