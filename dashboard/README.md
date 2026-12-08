# Trackio dashboard of the reproductions

One [Trackio](https://github.com/gradio-app/trackio) dashboard for the runs of our reproductions, built only from
files committed in this repository: no training, evaluation or GPU, and no value typed by hand. A judge can pick runs
(variant, learning rate, seed, task, arm) and compare their curves.

- Space: [Neurips-2026-MLIntern-Repro/neurips26-repro-trackio](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-trackio)
  (app: <https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space>); storage: the bucket
  [Neurips-2026-MLIntern-Repro/neurips26-repro-trackio-bucket](https://huggingface.co/buckets/Neurips-2026-MLIntern-Repro/neurips26-repro-trackio-bucket).
- Trackio 0.46.0 (current release on 2026-12-01); pinned environment in [`env/requirements.txt`](env/requirements.txt), Python 3.12.
- Check: [`check_dashboard.py`](check_dashboard.py) reads every value back from the Trackio storage and compares it with
  its source file. Result on the local build: [`logs/check_dashboard.log`](logs/check_dashboard.log); on the files
  downloaded back from the bucket: [`logs/check_dashboard_bucket.log`](logs/check_dashboard_bucket.log). Both: 61,479 of
  61,479 values identical, 751 runs (the first five projects, 3 Dec).
- 2603.20103, added on 4 Dec once its 35 runs were committed: 3,605 of 3,605 values identical, 35 runs, privacy scan
  clean ([`logs/check_dashboard_2603.20103.log`](logs/check_dashboard_2603.20103.log), on the local build). In all: six
  projects, 786 runs, 65,084 values (until 8 Dec).
- 2509.23209, second training seed (seed 1) added on 8 Dec: the project went from 242 runs and 55,603 values to
  484 runs and 111,141 values (seed 1: 242 runs, 55,538 values), 111,141 of 111,141 identical to the committed files,
  on the local build ([`logs/check_dashboard_2509.23209_local.log`](logs/check_dashboard_2509.23209_local.log)) and on
  the file downloaded back from the bucket
  ([`logs/check_dashboard_bucket_2509.23209.log`](logs/check_dashboard_bucket_2509.23209.log)). The 242 seed-0 runs are
  unchanged ([`logs/seed0_unchanged_2509.23209.log`](logs/seed0_unchanged_2509.23209.log)). **In all now: six projects,
  1,028 runs, 120,622 values.** Agent trace (Claude Code, `tasks/trackio_seed1_task.md`):
  [chans/neurips26-repro-traces · 09446b43.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/09446b43.jsonl).
- Live check of the Space in headless Chromium, 1366 px and 390 px: [`logs/browser_live.log`](logs/browser_live.log)
  (5 of 5 projects pass; run on 3 Dec, before 2603.20103 was added). Again on 6 Dec (UTC) with all six projects,
  Space commit `93b77947`: [`logs/browser_live_six_projects.log`](logs/browser_live_six_projects.log), 6 of 6 pass,
  2603.20103 showing its 35 runs. Again on 8 Dec (7 Dec 23:14 UTC) after seed 1 of 2509.23209 was uploaded, Space
  commit `4711ab2a`: [`logs/browser_live_2509.23209_seed1.log`](logs/browser_live_2509.23209_seed1.log), 6 of 6 pass,
  2509.23209 showing 484 runs, and its seed-0 and seed-1 run-filter links listing 60 runs each.
  The same check on the local server before the upload:
  [`logs/browser_local_2509.23209_seed1.log`](logs/browser_local_2509.23209_seed1.log), 6 of 6 and both links.

## Projects

Trackio keeps only `[A-Za-z0-9_-]` in a project name, so the arXiv id is written with `_`.

| Project | Runs | Run name | Step | Metrics | Sources (paper folder) |
|---|---|---|---|---|---|
| `2605_27946-sgprop` | 488 | `<sweep>/<variant>/<SG lr>/s<seed>`; backprop `<sweep>/backprop/s<seed>` | training step; evaluations at 200, 400, ..., 1000 | `eval/reward` (clean evaluation reward), `eval/grad_mse` (per-sample gradient-estimation MSE, not x10^3) | `results/modal/seeds_cpu2/analysis/runs_long.csv` (240 runs), `results/modal/table4_t4/ours/results/analysis/all_runs_long.csv` (48), `results/modal/seeds_cpu2_plr3e-3/analysis/runs_long.csv` (200); hardware from `results/modal/<sweep>_runs.jsonl`, entry point from the first line of `logs/modal/<sweep>_*.log`, policy lr from `modal_app.py` |
| `2605_05755-icrl` | 10 | `sarsa/seed<s>`, `ac/seed<s>` | training update K | `train/loss` (every 100 updates, 4 digits as printed), `cosine/P12`, `cosine/V21` (K = 100, 500, 1000, 5000; signed), `heldout/transformer_return`, `heldout/teacher_return`, `heldout/oracle_return`, `heldout/random_return` (K = 5000) | `logs/train_<algo>_seed<s>.log`, `results/ours.json` |
| `2605_25267-qbarrier` | 2 | `SCARED/seed42`, `SCARED+Q-Barrier/seed42` | epoch at whose start validation ran (10, ..., 130) | `val/average_return` (mean raw return per 1,500-step context, 10 validation goals) | `logs/train_{scared,shield}_seed42_modal.log` (the values of the README section *Validation return during training*, at full printed precision) |
| `2509_23209-cvicrl` | 484 (242 per training seed: 2 training runs and 240 evaluation streams) | training seed 0: `train/<task>`; `eval/<task>/<arm>/ts<torch seed>/stream<ii>`. Training seed 1: the same with `seed1/` in front | epoch (training); index of the completed episode in the stream, from 0 (evaluation) | `train/loss_per_token`, `train/val_loss_per_token`; `eval/episode_return` | for `<s>` = 0 and 1: `results/train/seed<s>/<env>/metrics.json` and `run_manifest.json`; `results/eval/seed<s>/<env>/{normal,zero,frozen,normal_ts1,normal_ts2,frozen_final}.json` (20 streams each) |
| `2508_18741-softbrm` | 9 | `seed<s>/<data>/H<width>`, `seed1/iid/H16/T80000` | sample size n | `excess_msbe/sgda_mean`, `excess_msbe/sgda_se`, `excess_msbe/exact_minimizer_mean`; `n_x_excess_msbe/sgda`, `n_x_excess_msbe/sgda_se`, `n_x_excess_msbe/exact_minimizer` (= n times the mean or SE) | `results/seed{0,1}/summary.json`; the T = 80,000 run and the `T` values from `results/figures/rate_check.csv` |
| `2603_20103-fb` | 35 | `k<k>/gamma<gamma>/d<d>/seed<s>` | environment step (validation every 10k) | `val/mean_return` (mean of the 20 validation episodes, as the authors' code computes it for checkpoint selection), `test/return_model_top_1` (at the selected checkpoint's step), `test/return_last` (at step 1,000,000) | `results/per_seed.csv`; each run's `evaluations.npz` from the results dataset [chans/fb-fourrooms-spectral-repro](https://huggingface.co/datasets/chans/fb-fourrooms-spectral-repro) at commit `6ff6a22a` (`*.npz` is not in git) |

Every run's config holds the settings to filter on and:

- `paper`: the arXiv id;
- `source`: the repository paths of every file the run's values and settings were read from (`; `-separated);
- `source_commit`: the latest commit that touched any of them. The importers refuse files that are untracked or
  modified, and the check confirms that each file still equals `git show <source_commit>:<path>`.

Config fields per project:

- 2605.27946: `sweep`, `variant`, `sg_lr` (as written in the CSV; `none` for backprop), `policy_lr`, `seed`,
  `hardware` (`Modal CPU, 1 core, 2 threads` or `Modal T4 GPU`). Groups: `<sweep>/<variant>/<SG lr>`.
- 2605.05755: `algorithm`, `seed`. Groups: `SARSA`, `actor-critic`.
- 2605.25267: `method`, `use_shield`, `seed`, `epochs_trained` (from the training command in each log's first line).
- 2509.23209: `kind` (`train` or `eval`); training: `task`, `seed`, `epochs`, `batch_size`, `lr`; evaluation: `task`,
  `arm` (`normal`, `zero`, `frozen`, `frozen_final`), `torch_seed`, `stream`, `env_seed`, `in_table11` (true for the
  three Table 11 arms at torch seed 0), `checkpoint` (epoch and the first 12 hex digits of the SHA-256 the evaluation
  file names); every run: `training_seed` (0 or 1). Groups: `train`, `eval/<task>/<arm>/ts<torch seed>`; for seed 1
  `seed1/train`, `seed1/eval/<task>/<arm>/ts<torch seed>`.
- 2508.18741: `seed_set`, `data` (`iid`, `trajectory`), `width_H`, `T`. Groups: `seed0`, `seed1`.
- 2603.20103: `sweep_group` (`A`, `B`, `C`), `k`, `gamma`, `d`, `seed`, `selected_step` (the step of the checkpoint
  the verdict uses).

Using the dashboard: the run filter is a regular expression on the run name (for example
`^seeds_cpu2/(backprop|sg_same/3e-5)/` for the primary comparison of 2605.27946), and *Config filters* filter on
the fields above. The default smoothing is 10; set it to 0 (or add `&smoothing=0` to the URL) to see the logged
values. Metrics logged at one step only (the held-out returns of 2605.05755) are drawn as bars. For 2508.18741, tick
*Log scale X-axis*. URL parameters that work: `project`, `run_filter`, `smoothing`, `xmin`, `xmax`.

**Why the two training seeds of 2509.23209 are named differently.** Seed 0 was imported on 3 Dec as `train/...` and
`eval/...`, when it was the only seed. The paper README, the paper's Space page and the dashboard card link to
`run_filter=^eval/SimpleCrossingS9N3/(normal|zero|frozen)/ts0/`, and those links must keep showing the 60 seed-0
streams they showed before. So when seed 1 was added on 8 Dec, the seed-0 runs kept their names and the seed-1 runs
got the prefix `seed1/` (`seed1/train/<task>`, `seed1/eval/<task>/<arm>/ts<torch seed>/stream<ii>`). There is no
`seed0/` prefix. To pick a seed:

- by name, with a filter anchored at the start: `^eval/` or `^train/` for seed 0, `^seed1/` for seed 1 (without the
  `^`, `eval/` matches both seeds);
- or with *Config filters* on `training_seed`, which every run of the project has. In the training runs the older
  field `seed` holds the same number; in the evaluation runs `torch_seed` and `env_seed` are evaluation seeds.

Links: [Table 11 arms on SimpleCrossingS9N3, seed 0](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2509_23209-cvicrl&smoothing=0&run_filter=%5Eeval%2FSimpleCrossingS9N3%2F%28normal%7Czero%7Cfrozen%29%2Fts0%2F),
[seed 1](https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space/?project=2509_23209-cvicrl&smoothing=0&run_filter=%5Eseed1%2Feval%2FSimpleCrossingS9N3%2F%28normal%7Czero%7Cfrozen%29%2Fts0%2F).
With all 484 runs selected the project's plots take about 7 s to appear on the Space.

## Left out, and why

- **2603.20103:** only the mean of the 20 validation episodes is logged at each validation step, not each episode.
- **2605.27946:** the dashboard reads the committed long tables (evaluation steps 200-1000, the steps of the paper's
  tables); the per-run `evaluations.csv` files are in the results dataset on the Hub, not in git, and were not read.
- **2605.25267:** validation cost is not printed during training, so only the return is in the dashboard.
- **2508.18741:** the H = 32 values of the T = 80,000 check exist only in the raw JSONL on the Hub (the committed
  `rate_check.csv` holds its slope, not n x MSBE), so only H = 16 of that check is shown. The paper's own values are
  not logged as a run.
- **2509.23209:** per-stream AER, success rate and episode counts are not logged separately (AER is the mean of the
  logged episode returns of a stream). Token traces (`.npz`) are on the Hub, not in git.
- **2605.05755:** the least-squares scale factors and the authors' float32 cosines in `ours.json` are not logged.

## Rebuild and check locally (no Hub, seconds)

```bash
pip install -r dashboard/env/requirements.txt         # Python 3.12
python dashboard/build.py                             # writes dashboard/local/trackio (gitignored), ~20 s
python dashboard/check_dashboard.py                   # compares every stored value with its source
TRACKIO_DIR=dashboard/local/trackio trackio show      # local dashboard on http://127.0.0.1:7860
```

`build.py` replaces a project each time it runs (no duplicate runs). It logs through Trackio's public API:
`trackio.init(project, name, group, config)`, then `trackio.log(metrics, step=<explicit step>)` per step, then
`trackio.finish()`; runs are created in reverse order so the dashboard, which lists the newest run first, shows them
in the order of the table above.

What the storage holds besides the values: Trackio adds `_Created`, `_Group` and `_Command` to each config.
`_Command` is set to `python dashboard/build.py <paper>` (Trackio would record the real command line, which can hold
local paths). Provenance recording is off (`TRACKIO_RECORD_PROVENANCE=0`: no `_Code`, `_Environment`, `_Job`), the
Hub is offline while logging (so `_Username` stays empty), and system metrics and console capture are off. The check
fails if a config holds an absolute path, the local user or host name, or any of those keys.

The check ([`check_dashboard.py`](check_dashboard.py)) does not import the importers or Trackio. It opens each
project's SQLite file read-only, re-reads the sources with its own readers (for 2605.25267 it runs the README's
`grep -a -o 'Average Return : [0-9.]*'`; for 2509.23209 it also confirms that `metrics.json` equals the JSON lines of
the training log, and that each training seed's evaluation files name that seed's checkpoint: four distinct hashes,
each where the paper README lists it, and with `--sha256sums FILE` equal to `checkpoints/SHA256SUMS` of the Hub
dataset; for 2508.18741 that n x mean agrees with the plotted values in `rate_check.csv`), and requires
identical floats, no missing or extra values, matching configs and unchanged source files. It was tested by changing
one stored cosine by 1e-12, adding one extra point and writing a home path into a config: all three were reported.
For seed 1 of 2509.23209 it was tested again on a copy (one seed-1 return changed by 1e-12, one `training_seed` set
to 0, one seed-1 `checkpoint` set to seed 0's hash): all three were reported.

[`compare_runs.py`](compare_runs.py) compares two copies of one project's database and requires every run of the
older one in the newer one, with the same values and the same config (apart from the build time and a named new
field). It was used for seed 1 of 2509.23209, against the local build of 3 Dec and against the bucket's file before
and after the upload.

[`check_live.py`](check_live.py) opens the dashboard in headless Chromium (playwright 1.55.0) and checks each
project at 1366 px (project shown, run count equal to the local storage, one run selected on its own appears alone in
the plots) and at 390 px (loads, no sideways scroll). Since 8 Dec it also opens the two run-filter links of
2509.23209 (seed 0, seed 1) and requires 60 listed runs each, all selected, with the right start of the name. Results: [`logs/browser_local.log`](logs/browser_local.log)
(local `trackio show`), [`logs/browser_live.log`](logs/browser_live.log) (the Space):

```bash
pip install playwright==1.55.0 && playwright install chromium
python dashboard/check_live.py --url https://neurips-2026-mlintern-repro-neurips26-repro-trackio.hf.space --out shots/
```

## Deploying

[`deploy.py`](deploy.py) calls `trackio.sync(project, space_id=..., sdk="gradio")` per project. Trackio 0.46 keeps a
Space's data in an HF Bucket, `<space id>-bucket` by default, mounted at `/data`; Hub datasets as storage are
deprecated in this version. The first call creates the bucket and the Space (Trackio's `app.py`, requirements
`trackio[spaces,mcp]==0.46.0`). Trackio also stores the uploader's token as the Space secret `HF_TOKEN`; the
dashboard only reads, so `deploy.py` skips that unless `--keep-token` is given. It then writes the Space card from
[`space/README.md`](space/README.md) (Trackio's front-matter keys kept, `license: mit`, tags `neurips2026-repro`,
`trackio` and `paper-<id>` for each project in the bucket).

Deployed on 2026-12-03 ([`logs/deploy.log`](logs/deploy.log)): Space commit `76f96120ccca01a3057940c989f551c3aec6c864`
(Trackio's `app.py` and `requirements.txt`, then the card), CPU basic, no Space secrets; variables `TRACKIO_DIR`,
`TRACKIO_BUCKET_ID`, `GRADIO_MCP_SERVER` (set by Trackio). The bucket held `trackio/<project>.db` for the five projects;
the `.db-journal` files next to them are written by SQLite when the Space opens the databases (their headers are zero:
no pending transaction). The uploaded files differ in bytes from `dashboard/local/trackio` only because `trackio.sync`
adds a `project_metadata` row (`space_id`) to the local copy after uploading; the bucket check above reads the uploaded
files.

2603.20103 was added on 2026-12-04 (UTC) as the sixth project, as described below: its database went to the bucket
([`logs/deploy_2603.20103.log`](logs/deploy_2603.20103.log)), and the card row and link followed
([`logs/deploy_2603.20103_card.log`](logs/deploy_2603.20103_card.log); Space commit `a5df01d3`). Its values were
checked on the local build (above). The bucket read-back was run on 3 Dec and covers the first five projects; the
live browser check was repeated with all six on 6 Dec (UTC), 6 of 6 pass.

Training seed 1 of 2509.23209 was added on 2026-12-08 (7 Dec 23:06 UTC) with `bash dashboard/add_paper.sh 2509.23209`
([`logs/build_2509.23209.log`](logs/build_2509.23209.log), [`logs/check_dashboard_2509.23209.log`](logs/check_dashboard_2509.23209.log),
[`logs/deploy_2509.23209.log`](logs/deploy_2509.23209.log)). The bucket file `trackio/2509_23209-cvicrl.db` was
replaced (29,659,136 to 59,506,688 bytes). Replacing a project that is already there differs from adding one: the
running Space kept serving the old file (242 runs), Trackio's 180 s wait for the new runs timed out, and `deploy.py`
stopped before the card. After a restart of the Space (`HfApi().restart_space`) it showed 484 runs, and the card
(484-run row, seed-1 link) was written with `python dashboard/deploy.py --card-only`: Space commit
`4711ab2a6af1a2ce08f2e618ee39545f9b555dca`; against the commit before it (`93b77947`) only the 2509.23209 row and
link line differ. The bucket file was then downloaded back and checked (484 runs, 111,141 values identical; the 242
seed-0 runs equal to those of the file it replaced), and the live browser check was run (above).
The "Run dashboard (Trackio)" lines of the paper README and of the paper's Space page now name seed 1 and its link;
they were uploaded to the paper Space as commit `3ef9ea25` (parent `73425542`; only those lines differ: 1 in
`README.md`, 2 in `index.html`; both files read back equal, and the page checked at 1366 and 390 px).

## Adding a paper (how 2603.20103 was added)

Once a paper's runs are committed (for 2603.20103, `results/per_seed.csv` with all 35 runs), one command builds,
checks and uploads its project (ask the user before running it, it uploads):

```bash
bash dashboard/add_paper.sh 2603.20103 --validation-hub <dataset repo id>@<40-character commit>
```

For 2603.20103 the dataset was `chans/fb-fourrooms-spectral-repro@6ff6a22aff56a631a20ef2ebf3db0df5f5af78cc`.
`--validation-hub` names the Hub dataset, at a pinned commit, that holds each run's `evaluations.npz` (the
validation history: 20 episodes every 10k steps; `*.npz` is not in git). The importer finds a run's file by the last
folder of its `run_dir` in `per_seed.csv`. Without the option only the test returns are logged. The project gets
`test/return_model_top_1` (at the selected checkpoint's step), `test/return_last` (at step 1,000,000) and
`val/mean_return` (mean of the 20 validation episodes, as the authors' code computes it for checkpoint selection);
run names `k<k>/gamma<gamma>/d<d>/seed<s>`. Then add a row for it to [`space/README.md`](space/README.md) and rerun
`python dashboard/deploy.py 2603.20103` to update the card (done for 2603.20103).

## Files

| File | What it does |
|---|---|
| [`common.py`](common.py) | shared helper: environment, committed-source tracking, `RunSpec`, `log_project` |
| `import_<id>.py` | one importer per paper; `build_runs()` returns the runs; `python dashboard/import_<id>.py` builds that project |
| [`build.py`](build.py) | runs the importers into the local storage |
| [`check_dashboard.py`](check_dashboard.py) | the value check |
| [`compare_runs.py`](compare_runs.py) | old runs unchanged when runs are added to a project |
| [`check_live.py`](check_live.py) | the browser check (local server or the Space), with the 2509.23209 filter links |
| [`deploy.py`](deploy.py), [`add_paper.sh`](add_paper.sh) | upload to the Space; one-command add of a paper |
| [`space/README.md`](space/README.md) | the Space card |
| [`logs/`](logs/) | build, check, browser and deploy output |
