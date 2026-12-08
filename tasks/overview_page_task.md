# Task: one overview page for the five papers (static Space)

For a new Claude Code session started in this repo. Write every message, file and commit in English: the session
trace is published as it is. Before doing anything, read:
- `CLAUDE.md` and `README.md` (the paper table, *Next* and *Layout*);
- the five paper READMEs: the summary at the top, *Results* and *Verdict*: 2605.05755, 2605.25267, 2509.23209,
  2603.20103, 2605.27946. 2508.18741 (reserve) and 2505.23686 (dropped) are not on the page;
- one paper page, `papers/2603.20103-fb-spectral-alignment/hub/index.html`: its shared-ui CSS block, its verdict
  box colours, `<base target="_blank">` and the `<!-- repro-nav -->` footer;
- `cleanroom/README.md` (the checks by another agent) and `dashboard/README.md` (first part).

## Why

Our work is spread over six paper Spaces, five results datasets, two models, four apps, two RL environments, a
Trackio dashboard and a traces dataset. The GitHub README and the Hugging Face collection
[Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026](https://huggingface.co/collections/Neurips-2026-MLIntern-Repro/five-rl-paper-reproductions-neurips-2026)
list them, but nothing shows the five outcomes at a glance. Another participant's overview page gave us the idea
of a one-page summary. Take only the idea: do not copy its code, text, images or design, and do not name it or
link to it.

## What the page shows

One static page that fits in about two screens at 1366 x 768:

1. **Title and one factual line.** Five NeurIPS 2026 RL claims, re-run by AI coding agents (Claude Code, ML
   Intern), with every number on the page read from the committed results.
2. **Counts:** 5 papers; 3 verified, 1 falsified, 1 inconclusive.
3. **One row per paper**, in the order of the README table:
   - the claim as a plain question a computer-science undergraduate can follow. It must be faithful to the
     claim in the paper README, with no hype;
   - the paper title (linked to arXiv) and its arXiv id;
   - the verdict as a badge, in the paper pages' colours (verified green, falsified red, inconclusive amber), and
     as text too (not by colour alone), with the qualifier the README uses: for example "verified for two training
     seeds of our own", "falsified (reward part)", "inconclusive, reduced scale";
   - **one headline line: the comparison the verdict rests on**, paper against ours, with the uncertainty the
     README gives. For the falsified and the inconclusive paper, show the comparison that decides the verdict,
     not the one that matches best. If one number cannot carry the verdict honestly, use two short ones;
   - the agent and the compute in a few words (for example "Claude Code · local GPU", "Claude Code · Modal");
   - links: the paper Space (the logbook), the results dataset, the agent trace(s), and the apps, explainer,
     models and RL environments that belong to that paper. Use the README's links.
4. **How it was done**, four short items, facts only:
   - the agents, and that every session trace is public;
   - decision rules committed before the runs they judge;
   - the checks by another agent (Lor): the clean-room re-run, the review and the audit, with what each covered;
   - the compute: the local GPU, Modal and CPU.
5. **Footer:** the GitHub repo, the collection, the traces dataset and the Trackio dashboard, plus the
   `<!-- repro-nav -->` footer of the paper pages.

Leave out:
- any "why I chose this" text: those sections are the user's own;
- award claims or category names;
- credit amounts or balances;
- anything about other participants' work.

## Rules

- **Numbers come from the committed files, not by hand.**
  - `overview/build_overview.py` reads each headline number from the paper's committed result files and writes
    `overview/data.json`. If a number exists only in a README, read it from the README text and say so in the
    script.
  - The page renders from `data.json`.
  - `overview/check_overview.py`:
    - recomputes every number from its source;
    - checks that the verdict text matches the README status line;
    - checks with `HfApi(token=False)` that every Hub link is public;
    - checks that every GitHub link points to a file that exists in the repo.

    Commit its output log.
- **Style:** reuse the shared-ui block of the paper pages verbatim, so the page looks like the paper pages.
  - Light and dark (`prefers-color-scheme`).
  - No web fonts, images or video are needed; keep it light.
  - Keep `<base target="_blank">`.
  - Check it in a headless browser at 390 px (no sideways scroll) and 1366 px, as earlier sessions did.
- **Files:** everything goes in a new top-level folder `overview/`:
  - `index.html`, `data.json`;
  - the two scripts;
  - the Space card `README.md`;
  - a staging script with the private-string check of an existing `stage_hub.sh`.

  Do not edit any other path. The coordinator updates the top README, the collection and the paper pages' footer
  afterwards. Stage only your own paths (`git add <paths>`, never `git add -A`).
- **Space:** `Neurips-2026-MLIntern-Repro/neurips26-repro-overview`, `sdk: static`.
  - Card front matter as on the paper Spaces (license and tags `neurips2026-repro`), plus a `short_description`.
  - The card says where the numbers come from.
- No GPU, no Modal, no new runs.
- **Ask the user before:**
  - creating the Space. Show the five questions and the five headline lines first: the user checks the wording;
  - each upload. Diff against the live Space when it exists, upload with `parent_commit`, and read the files back;
  - pushing to GitHub. List every commit a push would send, as its own step, right before pushing.
- **Do not publish this session's trace**, and do not build tools to export or rewrite it.

## Report

- the five questions and headline lines, each with its source file;
- the check log result;
- the browser checks (local and live, 390 and 1366 px);
- the Space commit id and the git commits;
- the link text for the coordinator;
- anything left out, with the reason.
