# Task: page, figure, card and license polish (2605.05755, 2508.18741, 2509.23209)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md` and the READMEs of the three
papers before doing anything. Write every message, file and commit in English: the session trace is published as
it is.

A quality check of the repo and the Hub on 3 Dec (by another model) listed gaps on the pages and Hub cards. The
coordinator checked each item below against the live Spaces and datasets; the items that turned out wrong are
left out. No experiment is re-run here: verdicts and numbers stay as they are.

## Rules

- **Your scope:** `papers/2605.05755-icrl-transformer-theory/` (not `harbor/`), `papers/2508.18741-soft-brm-statistical-complexity/`,
  `papers/2509.23209-cv-icrl/` (paper page and `explainer/`), a root `LICENSE`, their Spaces and the Hub datasets
  named below.
- **Another session runs at the same time** ([`review_fixes_task.md`](review_fixes_task.md)) in the same working
  tree, on 2605.27946 and 2605.25267 and their Spaces and datasets. Do not edit those, `cleanroom/`, the top
  `README.md` or the traces dataset (the coordinator updates the last two). Stage only the files you changed
  (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Leave out** `papers/2603.20103-fb-spectral-alignment/`: its session is running.
- No Modal, no GPU (the FB session uses it), no long runs. CPU work that takes seconds (plots from committed
  results) is fine.
- **Ask the user before** uploading to any Space or Hub dataset and before pushing to GitHub. Commit as you go.
- Space ids: `Neurips-2026-MLIntern-Repro/<name>`. Upload with `HfApi().upload_folder` or `create_commit`;
  `hf upload` fails with 402 on Spaces. Pages keep `<base target="_blank">` and must not scroll sideways at 390 px.
  Check every changed page live at 390 px and 1366 px after upload.
- Figures come only from committed results or the runs' own figure files; say in the caption what is plotted and
  where the numbers come from.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **Bring the 2605.05755 and 2508.18741 pages into git.** Their Space `index.html` and `README.md` exist only on
   the Hub. Download both into `papers/<id>/hub/` and commit them unchanged first, so later diffs show. Then add
   `scripts/stage_space.sh` for each, modelled on `papers/2605.27946-synthetic-gradients-bandit/scripts/stage_space.sh`
   (the private-string check included), but copy the page once (not `hub/` as well). List the files each Space
   holds now (2605.05755: `run_all.py`, `requirements.txt`, `results/`, `logs/`; 2508.18741: `T80k/`, `seed0/`,
   `seed1/`, `smoke/`, `VERDICT.md`, `env/`, `environment.txt`, `run_reproduction.sh`) and make sure an upload
   from the staged folder loses none of them. Delete `style.css` from a Space only if no page uses it.
2. **Figures** (the hackathon scores figures with a rubric; both pages have none: 2605.05755 shows only the ML
   Intern badge, 2508.18741 shows no image).
   - 2605.05755: one SVG summary figure drawn from `results/ours.json` and the paper's Table 1 values in the
     README, e.g. 1 − |cos| against K for the five seeds next to Table 1, and the K = 5000 return against the
     teacher and oracle if `ours.json` has them. Script in `scripts/`, output in `results/figures/`; place it
     next to the verdict on the page.
   - 2508.18741: the run's own figures are already on the Space (`seed0/stability_vs_n.png`,
     `seed1/stability_vs_n.png`) but not on the page. Check which script writes them, then show them (or one SVG
     drawn from the committed raw results, if that reads better) with the slope −1 against the −1/2 reference
     and the T = 80,000 check (`T80k/`, seed 1, n = 3200 and 6400) that the README uses to explain the seed-1
     interval.
3. **Wording and README sync.**
   - 2508.18741 page: "reproduces the authors' raw results bit-for-bit (largest difference 9.3e-13 ...)"
     contradicts itself. Use the repo README's wording: agreement to about 1e-12 (9.3e-13 here, 1.5e-12 on the
     clean-room x86 VM).
   - 2508.18741 Space `README.md` is out of date: about 50 min (the clean-room VM took 62 min), 9.3e-13 only, a
     link to `blob/main/index.html`, no clean-room re-run and no traces. 2605.05755 Space `README.md` has no
     clean-room section or its trace. Make both match the repo READMEs (front matter plus the paper README, as
     the 2605.25267 and 2509.23209 Spaces do, unless that loses something the Space card has).
   - `papers/2508.18741-soft-brm-statistical-complexity/results/RAW_RESULTS.md`: 6 links still point to
     `huggingface.co/spaces/chans/...` (they redirect); point them to `Neurips-2026-MLIntern-Repro/...`.
4. **Explainer** (`papers/2509.23209-cv-icrl/explainer/`, Space `Neurips-2026-MLIntern-Repro/cvicrl-explainer`).
   Add the `<!-- repro-nav -->` footer the paper pages use. For tags, look at how other explainer Spaces in the
   org are tagged and follow that; do not invent a convention. If assembling the Space (page, `data.json`,
   `README.md` from `space_card.md`) takes more than one command, add a staging script.
5. **Dataset cards.**
   - `chans/transformer-icrl-table1-repro` (2605.05755): add links to the Space, GitHub, the Harbor task dataset
     (`Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755`) and this paper's agent traces (see the
     traces dataset README), and `license: cc-by-4.0`.
   - `chans/neurips26-repro-2508-18741`: describe `T80k/`, and link the Space, GitHub and the traces; keep its
     `license: mit`.
6. **Licenses** (the user's choice: code MIT, data and traces CC-BY-4.0; licenses already set stay as they are).
   - Root `LICENSE`: MIT, "Copyright (c) 2026 hf-neurips-repro contributors". Before writing it, look for files
     copied or adapted from the authors' repositories (compare with the pinned author code in `external/`, and
     search for "adapted from", "copied from" and the author repo names). Such files keep their authors'
     licenses: list them, with the upstream license, in a short note at the end of `LICENSE`.
   - Space front matter `license: mit` for 2605.05755 and 2509.23209 (2508.18741 already has it; 2605.27946 and
     2605.25267 belong to the other session).
   - Leave alone: the 2508.18741 dataset and Space (mit), `chans/qbarrier-safedarkroom-repro` (mit), the Harbor
     task dataset (mit), `chans/cvicrl-minigrid-table11-repro` and the explainer (cc-by-4.0).
7. **Report.** End with a list of what changed per item (done, or left with a reason), the commits, and every
   upload (repo, commit id). The coordinator adds it to the top `README.md`.
