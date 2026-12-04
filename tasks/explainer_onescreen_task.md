# Task: one-screen explainer for 2509.23209 (org card v20 rules)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`,
`papers/2509.23209-cv-icrl/README.md` and the current explainer (`papers/2509.23209-cv-icrl/explainer/`,
`scripts/build_explainer.py`, `scripts/check_explainer.py`) before doing anything. Write every message, file and
commit in English: the session trace is published as it is.

## Why

Org card v20 (2026-12-04) defines the *Explainer* entry as: "A public, interactive, single-page Space (Gradio or
static HTML) that fits on about one screen and explains a concept from the paper that you found confusing, for a
general technical audience (for example a computer science undergraduate). We look at the UX and at how well it
explains. The README has a section written by you on why you chose this concept, what was confusing about it and how
your Space explains it." Our Space `Neurips-2026-MLIntern-Repro/cvicrl-explainer` is a six-section walkthrough
about 9.5 screens tall at 1366 x 768. The organisers' example
(`Neurips-2026-MLIntern-Repro/neurips26-explainer-razer`, one `index.html`) is 1.1 screens. Look at it for scale
and form; it is another participant's work, so do not copy its text or code.

## Steps

1. **Pick one concept with the user.** Propose two or three concepts from the paper and our reproduction, each in
   two sentences with what the one screen would let the reader do. Candidates: the value token as the policy's note
   to itself and what zeroing or freezing it does; the running maximum that the token is written back from; our
   finding that the level of the note matters. The concept must be one the user found confusing, so the user picks.
2. **Build the page** as static HTML in `papers/2509.23209-cv-icrl/explainer/` through the build script, so every
   number comes from committed result files, and extend the check script so it compares the page and its data with
   them again.
   - At 1366 x 768 the page fits in the viewport: `document.documentElement.scrollHeight` at most about 1.15 x the
     viewport height. At 390 x 844 it has no sideways scroll and is at most about 2 screens tall.
   - Interactive on real data: at least one control (for example the arm, normal / zero / frozen, or a step slider)
     that changes what the reader sees, with the numbers it shows taken from our evaluation traces.
   - One idea per screen region, short sentences, labelled axes, no jargon without a one-line gloss.
   - Keep `<base target="_blank">`, the shared-ui style block and the repro-nav footer (a compact footer below the
     fold is fine). No outside scripts, no tracking.
   - Keep the current walkthrough available as `walkthrough.html` in the same Space, linked once from the new page.
3. **README (Space card).** You write the front matter (keep the tags, add none that claim a category), a short
   description, sources (dataset revision, model, commits), files, and limits. Leave a section headed
   `## Why I chose this concept` with the placeholder comment `<!-- written by the user -->` and nothing else.
   **Do not draft, suggest or edit that section's wording.** Ask the user for the text and insert it verbatim. You
   may point out a factual mistake in it; the user decides. Do not upload a card without the user's section.
4. **Check** locally (headless browser at 1366 x 768 and 390 x 844: height, sideways scroll, controls, console
   errors), then after the upload on the live Space. Use the browser setup of earlier sessions.

## Rules

- Do not change the 2509 verdict, results or README text beyond the explainer link and its description. The
  coordinator edits the top `README.md`. Leave out `papers/2603.20103-fb-spectral-alignment/`. Stage only your own
  paths (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** each upload to the Space and before pushing to GitHub.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Report

The concept chosen, what the page shows and lets the reader do, the measured heights, the check output, commits,
every upload (repo, commit id), and anything left out with the reason.
