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

## Amendments (8 Dec, after a review with the frontend-design skill)

The coordinator reviewed this task against the frontend-design skill. Where the two disagree, these points win over
the steps above.

- **Brief.**
  - Subject: logbooks of five RL paper reproductions.
  - Audience: hackathon judges, ML researchers and community voters.
  - Primary job: within one screen, show what the paper claimed, what we found and where the evidence is, so that
    a sceptical reader trusts it.
- **Design plan first.** Follow the skill's two passes:
  - write the token plan (4-6 named hex colours, typefaces and their roles, a layout wireframe in ASCII, and
    principles);
  - check it against the skill's list of generic defaults;
  - show it to the user together with the pilot screenshots, before going past the pilot.
- **One signature element: the paper-against-ours mark.**
  - The small figure of item 4 (paper value and ours, with intervals, on an honest scale) is the one bold
    element. Use the same mark in the headline line of each paper page (item 1), so the overview and the pages
    share it.
  - Keep everything around it quiet.
- **No number tiles.** Drop the "larger number tiles" for 5 / 3 / 1 / 1 in item 4: a big number with a small label
  is the default hero treatment. The verdict counts can stay a quiet line. The five marks are what the page opens
  with.
- **Links in aligned columns, not chips.**
  - Replace item 5's buttons with a grid in which every row puts Logbook, Data and Trace in the same column, and
    apps or extra traces after them, in a muted style.
  - The same thing sits in the same place in all five rows. Avoid long middle-dot runs and pill kits.
- **Provenance as a small definition list** (Paper, Author code, Data, Agent, Compute), not a middle-dot string.
- **Title.**
  - Make the paper's title the heading, and "Reproduction of the Table 4 claim" (the same words) a plain line
    under it, without the spaced em dash.
  - The text check allows this: the same words in a new order, with the dash removed.
- **Typography.**
  - You may self-host one OFL typeface for prose, with its licence file next to it: at most two woff2 files and
    about 100 KB in all, no CDN. Choose it for this subject and say why.
  - Use tabular figures for all numbers.
  - No ALL-CAPS labels, no eyebrows above headings, no single word accented in a heading.
- **Boxes.** Only the verdict gets a coloured treatment. Other boxes (the plain-words summary, the quoted claim)
  become typographic blocks, not more tinted cards.
- **Quality floor:**
  - visible keyboard focus;
  - `prefers-reduced-motion` respected, with no entrance animations;
  - WCAG AA contrast in both modes;
  - 390 px with no sideways scroll.
- **Unchanged:** the text-check rule, the pilot step, the do-not-touch list, the repro-nav footer and the
  upload rules.

## Amendments 2 (8 Dec, after a check with the ui-ux-pro-max skill)

The coordinator measured the live pages and the pilot files as they stood mid-pilot, at 390 and 1366 px in light
and dark mode. Same precedence as above.

- **Smallest text: at least 12 px.**
  - Pilot: the mark's labels and ticks are 10.5 px (33 text runs on the overview), and so is the mark caption on
    the paper page. Code in tables is 11.4 px. On the live pages, code goes down to 10.1 px.
  - Give SVG text the text colour token. The contrast scans read `color`, not `fill`, so check the SVG text
    separately.
- **Link targets.**
  - On the pilot overview, 27 of the 30 grid links are 21 px tall at 1366 px.
  - Links outside sentences (the link grid, the table of contents, the provenance list) need a target of at least
    24 px (WCAG 2.2, 2.5.8): use padding, with about 8 px between targets.
- **Figures reserve their space.**
  - None of the 11 figure `<img>` tags on the five measured pages has `width` and `height`, so the page jumps as
    they load.
  - Add the files' intrinsic sizes as attributes, with `height: auto` in CSS, and `loading="lazy"` for figures
    below the first screen. The figure files stay unchanged.
- **Deep links.**
  - 2605.27946 has ids on 17 of its 20 headings; the other measured pages on 0 to 2.
  - Give every h2 and h3 on the six pages an `id`, so the README and the overview can link to a section. Visible
    text does not change.
- **Wide tables at 390 px.**
  - They scroll inside a wrapper (up to 1013 px wide), except on 2605.05755, which has no wrapper. Use the same
    wrapper there.
  - Optional: a sticky first column for results tables wider than the screen.
- **Colour is never the only signal.** Keep the verdict word next to its colour, and keep the paper and ours
  marks different in shape. The pilot already does both.
- **Not taken from the skill's generated design system:**
  - the Google Fonts import (we self-host);
  - scroll-reveal motion and hover transitions;
  - its landing-page section patterns.
