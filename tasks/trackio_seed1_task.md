# Task: add the second training seed (seed 1) of 2509.23209 to the Trackio dashboard

For a new Claude Code session started in this repo. Write every message, file and commit in English: the session
trace is published as it is. Before doing anything, read:
- `CLAUDE.md` and `README.md`;
- `dashboard/README.md` (all of it), `dashboard/import_2509_23209.py`, `dashboard/common.py`, `dashboard/build.py`,
  `dashboard/check_dashboard.py` (`exp_cvicrl` and the 2509.23209 source checks), `dashboard/check_live.py`,
  `dashboard/deploy.py`, `dashboard/add_paper.sh` and `dashboard/space/README.md`;
- `papers/2509.23209-cv-icrl/README.md`, *Second training seed* and *Results*. The seed-1 files are committed:
  `results/train/seed1/<env>/{metrics,run_manifest}.json` and `results/eval/seed1/<env>/<arm>.json`.

## Why

The dashboard's project `2509_23209-cvicrl` holds seed 0 only: 2 training runs and 240 evaluation streams (2 tasks ×
6 arm files × 20 streams). Seed 1 was trained and evaluated on 7 Dec with the same settings, and the paper is now
"verified for two training seeds of our own (0 and 1)". The user asked on 8 Dec to add seed 1 to the dashboard.

## Rules

- **Values come only from the committed files**, as for every other project. `check_dashboard.py` checks every
  logged value against its source; extend it to seed 1. Do not edit any file under `papers/` except the
  dashboard lines named in step 4.
- **Keep the seed-0 run names** (`train/<task>`, `eval/<task>/<arm>/ts<torch seed>/stream<ii>`). The links in the
  paper README, the paper Space page and the dashboard card filter on `^eval/...`, and they must keep showing
  what they show now.
  - Name the seed-1 runs with a prefix, for example `seed1/train/<task>` and
    `seed1/eval/<task>/<arm>/ts<torch seed>/stream<ii>`, with groups to match.
  - Add a `training_seed` config field (0 or 1) to every run of the project.
  - Say in `dashboard/README.md` why the two seeds are named differently.
- **No GPU, no Modal.**
- **Work only in** `dashboard/`, plus the dashboard lines in step 4. Stage only your own paths (`git add <paths>`,
  never `git add -A`).
- **Ask the user before:**
  - the upload (`add_paper.sh` / `deploy.py` upload the project to the Space's bucket, and the card to the
    Space);
  - the paper Space upload in step 4;
  - pushing to GitHub. List every commit a push would send, as its own step, right before pushing.
- **Do not publish this session's trace**, and do not build tools to export or rewrite it.

## Steps

1. **Import.**
   - Extend `import_2509_23209.py` to both training seeds: for seed 1, 2 training runs and 240 evaluation
     streams. The project grows from 242 to 484 runs.
   - Check that each seed-1 evaluation file's `checkpoint_sha256` is the seed-1 checkpoint listed in the paper
     README (and in `checkpoints/SHA256SUMS` of the Hub dataset), not seed 0's.
2. **Build and check locally.**
   - Run `build.py 2509.23209` and `check_dashboard.py 2509.23209`: every value must equal its source.
   - Check that the seed-0 runs are unchanged: same names, same values, same config apart from the new
     `training_seed` field.
   - Run the browser check on the local server (`check_live.py`, 1366 and 390 px).
   - Commit the scripts and logs.
3. **Upload (after the user agrees).**
   - Upload with `add_paper.sh 2509.23209`.
   - Update the card row in `space/README.md` (484 runs: what they are) and add a link that shows the seed-1
     Table 11 arms on one task, next to the existing seed-0 link. Then run `deploy.py 2509.23209` for the card.
   - Run the live browser check against the Space. Commit the deploy and browser logs.
4. **Text.**
   - `dashboard/README.md`: the project table row, the totals line (now 786 runs and 65,084 values; give the new
     totals from the build log), the run-name note and the deploy record.
   - The "Run dashboard (Trackio)" line in `papers/2509.23209-cv-icrl/README.md` and the matching line in
     `hub/index.html`: say that seed 1 is there and give its link. Keep the shared style block,
     `<base target="_blank">` and the repro-nav footer.
   - Then, after the user agrees, upload the paper Space's `README.md` and `index.html`. Build them the way
     `scripts/stage_hub.sh` does: front matter plus README, and the `__DATASET__` substitution. Diff them against
     the live Space first: only the dashboard lines should differ. Upload with `parent_commit` and read the files
     back.

## Report

- the run and value counts before and after, and the check results (sources, seed-0 runs unchanged, browser
  checks local and live);
- the new run names and links;
- the Space and bucket commit ids, and the git commits;
- anything left out, with the reason.
