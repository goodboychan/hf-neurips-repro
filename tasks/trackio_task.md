# Task: one Trackio dashboard for the runs of our reproductions

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md` and the READMEs of the papers
named below before doing anything. Write every message, file and commit in English: the session trace is published
as it is.

## Why

The hackathon asks entrants to do the research on Hugging Face infrastructure, including experiment tracking with
Trackio ("log the metrics of every run and compare runs in a dashboard"). Other entries in the organisation have
Trackio Spaces; ours have none. `papers/2605.05755-icrl-transformer-theory/run_all.py` has a Trackio hook, but no
dashboard was ever published. A dashboard built from our committed logs lets a judge pick runs (variant, learning
rate, seed) and compare their curves, without changing any result.

## Rules

- **Committed results and logs only.** No training, no evaluation, no Modal, no GPU. Every value in the dashboard
  must come from a committed file in this repo (or a Hub dataset at a pinned revision) and be traceable to it.
- Write a check (`dashboard/check_dashboard.py`) that reads the logged data back from the Trackio storage and
  compares every value with its source file; commit its output log. Report mismatches; do not hand-edit values.
- First read the Trackio documentation and source for the version you pin: how to log historical points at
  explicit steps, how runs carry a config (for filtering), and how to deploy to a Space with a Hub dataset for
  storage. Test locally before creating anything on the Hub. Pin Trackio and every package.
- Files go in a new top-level folder `dashboard/` (not `trackio/`: a folder of that name would shadow the package):
  one importer per paper, a shared helper, the check, a README describing projects, runs, metrics and sources.
- Do not edit the paper folders, the paper READMEs or pages, or the top `README.md`. The coordinator adds the links.
  Other sessions share this working tree: stage only your own files (`git add dashboard/ ...`, never `git add -A` or
  `git commit -a`).
- **Leave out** `papers/2603.20103-fb-spectral-alignment/` for now: its runs are still going. Write the importers so
  that a project for it can be added later from its committed logs with one command, and describe that command in
  `dashboard/README.md`.
- **Ask the user before** creating the Space or the storage dataset, before each upload and before pushing to GitHub.
  Space id: `Neurips-2026-MLIntern-Repro/neurips26-repro-trackio`; for the storage dataset follow Trackio's default
  naming unless the docs say otherwise, under the same organisation or `chans/`, and say which in the question. Card:
  `license: mit` (dataset: `cc-by-4.0`), tags `neurips2026-repro`, `trackio`, plus `paper-<id>` for each paper in it.
- After upload, check the live dashboard in a headless browser at 1366 px (and that it loads at 390 px): each
  project opens and a run can be selected. Use the same browser setup as earlier sessions.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Projects (find each source first; if one is missing or ambiguous, say so instead of guessing)

1. **2605.27946** (sgprop): every run of the 40-seed sweep (`results/modal/seeds_cpu2/analysis/runs_long.csv`), the
   Table 4 rerun on T4 (`results/modal/table4_t4/ours/results/analysis/all_runs_long.csv`) and the open lead
   (`results/modal/seeds_cpu2_plr3e-3/analysis/runs_long.csv`): reward and gradient MSE at each evaluation step; run
   config: sweep, variant, SG lr, policy lr, seed, hardware. Run names that sort well (for example
   `seeds_cpu2/sg_same/3e-5/s07`).
2. **2605.05755** (transformer ICRL): the ten training runs (SARSA and actor-critic, seeds 0-4): the cosines at
   K = 100, 500, 1000, 5000 and the held-out returns (`results/ours.json`), and training loss curves if the committed
   `logs/train_*.log` hold them.
3. **2605.25267** (Q-Barrier): the validation return (and cost, if logged) every 10 epochs of the two seed-42
   trainings, SCARED and SCARED + Q-Barrier; the README section on validation returns names the logs and the command
   that extracts them.
4. **2509.23209** (CV-ICRL): the training of the seed-0 checkpoint (per-batch or per-epoch losses from the committed
   training logs or `metrics.json`) and, if it fits Trackio's model, the 20 evaluation streams per arm as runs.
5. **2508.18741** (soft BRM): only if a natural run structure exists in the committed raw results (for example
   n x excess MSBE against n per width and data regime); skip it otherwise and say why.

## Report

The projects and run counts, the check result, commits, every upload (repo, commit id), the live check, the text of
the links the coordinator should add (one line per paper), and anything left out with the reason.
