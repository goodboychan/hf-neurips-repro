# Task addendum: publishing 2603.20103 (FB) under org card v20

For the FB session (or a new session) once groups B and C are evaluated and the verdict is written. It adds to
`papers/2603.20103-fb-spectral-alignment/task.md`; where they differ, this file wins. Write every message, file and
commit in English: the session trace is published as it is.

## What changed

Org card v20 (2026-12-04): a submission is accepted only with at least one build entry, and the *Open artifact*
entry is "a link to the model, dataset or tool that came out of your reproduction, public on the Hub, with a card
that explains it". For this paper that entry is the results dataset below, and, if the verdict is *falsified*, also
the *Falsification* entry ("the script in your Space that shows the problem, and what kind of problem it is").

## Steps (ask the user before creating, uploading or pushing anything)

1. **Space** `Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103` (the organisation, not `chans/` as `task.md`
   says), static, built like the other paper pages: copy the shared-ui style block, `<base target="_blank">` and the
   repro-nav footer from `papers/2605.25267-q-barrier-safe-icrl/hub/index.html`; card front matter with `license`,
   tags `neurips2026-repro` and `paper-2603.20103`, and a `short_description`. The page shows the claim, the
   falsification rule as fixed before the runs, the results table and figure, the verdict, deviations, how to re-run
   (from the committed evaluation files in seconds, and from scratch with the time it takes), and the links.
2. **Results dataset** (the open artifact): the checkpoints that the verdict uses (`model_top_1.zip` and
   `last_1000000.zip` of every run), the evaluation outputs and the tables, with a card that explains what is
   inside, how to load a checkpoint and re-run the evaluation, the pinned author commit and its license, and the
   sizes. Name it like the others (for example `chans/fb-fourrooms-spectral-repro`). Large files go to the Hub only.
3. **If the verdict is falsified:** the Space holds the script that reproduces the failing comparison from the
   committed evaluation files, and the page says what kind of problem it is.
4. **Dashboard:** `bash dashboard/add_paper.sh 2603.20103 --validation-hub <repo>@<commit>` (see
   `dashboard/README.md`); it uploads, so ask first.
5. **Scrub** before every upload: the submission form flags keys, tokens, email addresses and home folders. The
   author code's config dumps in the training logs contain `features_extractor@algorithm.goal`, which is not an email
   address; leave it, but check that no real one, no home path and no host name is in any uploaded file.

## Rules

- The verdict follows the rule fixed before the runs; report robustness checks as written in the README.
- Do not edit the top `README.md` or other papers' pages and footers: the coordinator adds the links.
- Do not write the submission takeaway: the form requires the user's own words.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.
