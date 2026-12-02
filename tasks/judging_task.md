# Task: judging polish for three finished papers (pre-registration, Modal provenance)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md` and the READMEs of
2605.27946, 2605.25267 and 2509.23209 before doing anything. Write every message, file and commit in English:
the session trace is published as it is.

The verdicts are final. This task makes two things easy for judges to check, ideas taken from other hackathon
entries:

- each decision rule was fixed before the results it judges;
- every Modal run is accounted for.

## Rules

- **No new experiments.** No runs, no Modal, no GPU (another session trains on it).
- **Do not change** results, decision rules or verdicts. Write no new claims: everything comes from git
  history, logs and committed files.
- **Leave out** `papers/2603.20103-fb-spectral-alignment/`. Its session is running and edits that folder.
- **Ask the user before** uploading to any Space and before pushing to GitHub. Commit as you go, one paper at a
  time.
- **Space ids.** The Spaces are being moved from `chans/` to the hackathon org `Neurips-2026-MLIntern-Repro`.
  Before uploading, check with `HfApi().repo_exists` which id exists and use that one. Upload with
  `HfApi().upload_folder`; `hf upload` fails with 402 on Spaces.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **A "Pre-registration" section in each of the three READMEs.**
   - **The rule came first.** Name the commit that fixed the decision rule or falsification test, with its
     hash, UTC date and a link `https://github.com/goodboychan/hf-neurips-repro/commit/<hash>`. Name the first
     commit that holds results that rule judges. Together they show the rule came first.
   - **Later changes.** List every later change to the rule or the analysis code with its commit and reason,
     for example reporting-only fields.
   - **Source.** Work from `git log --follow -p` on the files that hold the rules (for example
     `scripts/analysis_seeds.py`, `scripts/aggregate.py` and the README sections).
   - **Nothing backdated.** If a rule was written after some results existed, say so plainly.
2. **Modal provenance for 2605.27946 and 2605.25267.** Write `results/modal/attempts.md` and `attempts.json`
   with a script that reads the committed logs.
   - **Per Modal app run:** UTC date, app id (`ap-…`), entry point, hardware, number of containers and outcome,
     failed or stopped runs included. Add the billed cost where the README or the billing logs give it, and a
     total.
   - **No account name.** The "View run at" URLs contain the Modal workspace name, which is the account name.
     Keep only the app ids.
   - **Link it** from each README's Modal section.
3. **2605.27946 figure.** Put "no 3-seed subset reaches the paper's gap at all four steps 400–1000 (0 of 9,880)"
   into the figure itself: the subtitle in `scripts/plot_gap.py`. Regenerate the PNG and SVG, and check that the
   plotted numbers are unchanged.
4. **2605.27946, re-run level a.** Make `scripts/recompute_from_csv.py` print, at the end, the claim's own check
   and the joint 0-of-9,880 statistic. The no-Modal path then shows the falsification in one command. Change
   only this summary print; the analysis scripts stay as they are.
5. **Spaces.** Stage each paper's Space with its staging script, or copy the changed files for 2605.25267.
   Show the user the file differences against the live Space, upload after the user agrees, check the live
   pages, and ask before pushing.
