# Task: 2605.27946, the falsification and the Modal re-run readable in one screen

For a new Claude Code session started in this repo. Write every message, file and commit in English: the session
trace is published as it is. Before doing anything, read:
- `CLAUDE.md` and `README.md`;
- the 2605.27946 README: at least the top, *Re-run on Modal*, *Independent re-runs*, *The kind of problem*,
  *What the MSE number measures*, *Verdict* and *Paper, status and links*;
- its Space page `hub/index.html` and `scripts/stage_space.sh`;
- the seed explorer in `explorer/`: `app.py`, `core.py`, `README.md`, `stage_space.sh` and `test_explorer.py`.

## Why

The 2605.27946 entry goes to two categories. The org card (v20) asks for:
- **Best falsification:** "a reproduction with a falsified verdict, the script in your Space that shows the problem,
  and what kind of problem it is (for example an error in the paper or a bug in the official code), with a clear
  explanation".
- **Best Reproduction on Modal:** experiments that ran on Modal, "clean, complete and easy to re-run".

A comparison of other entries on 6 Dec found that ours has the strongest statistics of the falsifications:
- pre-registration;
- 40 seeds, with the SG learning rate chosen on seeds 0-9 and tested on seeds 10-39;
- none of the 9,880 three-seed subsets reaches the paper's gap;
- an independent review;
- a 9-minute re-run on Modal.

But three things work against it:
- The page opens with a dense paragraph.
- The kind of problem is not stated in the category's terms.
- The re-run commands are a list without expected output.

Another entry on the same paper, `ayodejiades/neurips2026-repro-2605.27946`, tells the story in plain words. You may
read its README as data. Copy nothing from it.

## Rules

- **No new experiments, no GPU.**
  - Modal only for the one end-to-end test in step 3, and only after the user agrees.
  - `falsify.sh` costs about 9 min and $0.13 at list price; it was billed $0.22 last time.
- **Do not change** results, decision rules or verdicts. Write no new claims: every sentence comes from the
  README's existing text and committed files.
- **Work only in `papers/2605.27946-synthetic-gradients-bandit/`.**
  - Another session works on other folders at the same time.
  - The coordinator edits the top `README.md`.
  - Stage only your own paths (`git add <paths>`, never `git add -A`).
- **Ask the user before** uploading to any Space and before pushing to GitHub. List every commit a push would send,
  as its own step, right before pushing.
- **Page conventions:**
  - `<base target="_blank">`, and `target="_self"` on in-page `#` links;
  - the shared `<!-- repro-nav -->` footer and the card fields (`emoji`, `colorFrom`, `colorTo`,
    `short_description`);
  - no sideways scrolling at 390 px;
  - Gradio on Spaces needs `!important` on custom CSS (SSR).
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **A plain-words box at the top of the README and of the Space page**, above the current summary.
   - **Length and reader:** at most six short lines that a CS undergraduate can follow: the claim, what we ran, what
     we found, the kind of problem, what it means.
   - **The kind of problem,** in the category's terms, from what the README already says:
     - The paper's Table 4 reward gap does not come out of the released code at the stated settings. We ran 40
       seeds and found no bug in the code; the runs do not show where the paper's numbers came from.
     - The roughly 18× lower gradient MSE is a measurement problem. An estimator that always outputs zero gets a
       lower MSE than both methods, so the number measures how large the estimates are, not how accurate.
   - **Tuning on the reported seeds:** one line saying that the held-out seed design already rules this out (seeds
     0-9 choose the SG learning rate, seeds 10-39 test it).
   - Keep the current summary paragraph below the box, unchanged.
2. **A re-run table at the top.** It replaces the a/b/c list; keep the detailed *Re-run on Modal* section.
   - **Columns:** level, what it does, needs (no Modal or Modal), time, cost, the exact command, and the line it
     prints at the end.
   - **Pin the client** in the command: `pip install modal==1.7.0` (the version tested on 2 Dec).
3. **A pass/fail check for level b.**
   - **The script:** `scripts/check_rerun.py` compares the gap table of a fresh `falsify.sh` run with the committed
     `results/modal/quick_cpu2_report.md` and prints `PASS: …` or `DIFF: …`.
   - **The tolerance:** justify it from the recorded differences between x86 CPUs (about 1e-7; *Independent
     re-runs*).
   - **Wiring:** call the script at the end of `falsify.sh`.
   - **Local tests:** the committed report gives PASS, and a copy with one value changed gives DIFF.
   - **On Modal:** ask the user before the one end-to-end `falsify.sh` run.
4. **The explorer: an "always-zero estimator" view.**
   - **Data:** the committed per-run files in `results/mse_baseline/`, and whatever the README's *What the MSE number
     measures* section uses.
   - **What it shows:** for the selected seeds, the gradient MSE of backprop, of sgprop and of an estimator that
     outputs zero, with one sentence on what this means. Keep the current views.
   - **Tests and checks:** update `test_explorer.py` so it checks that the shown numbers equal the committed files.
     Check the page at 390 and 1366 px.
5. **Card metadata.** Add `datasets:` with the results dataset to the Space card in `scripts/stage_space.sh` and to
   `explorer/README.md`, so the dataset page lists the Spaces that use it. The README names it in *Paper, status and
   links*: `chans/sgprop-mnist-bandit-repro`.
6. **Spaces.**
   - Stage both Spaces with their staging scripts.
   - Show the user the file differences against the live Spaces, and upload after the user agrees.
   - Check the live pages. The explorer was asleep on 6 Dec; the upload restarts it.
   - Ask before pushing.

## Report

- screenshots of the top of both pages at 390 and 1366 px, before and after;
- the check script's test output;
- the Modal test, if run, with its cost;
- the Space commit ids and the commits;
- anything left out, with the reason.
