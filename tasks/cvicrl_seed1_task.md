# Task: train and evaluate a second training seed (seed 1) for 2509.23209 on the local GPU

For a new Claude Code session started in this repo. Write every message, file and commit in English: the session
trace is published as it is. Before doing anything, read:
- `CLAUDE.md` (above all *Local GPU memory*) and `README.md`;
- `papers/2509.23209-cv-icrl/README.md`: *Timing (local, measured) and cost estimate*, *Decision rule*,
  *Pre-registration*, *Results*, *Verdict*, *Deviations* (item 7, *Scale*) and *Re-running*;
- `run.sh`, `scripts/local_launch.sh`, `scripts/mem_watchdog.sh`, `scripts/aggregate.py`, `scripts/plot_results.py`;
- the pages that state the seed count: `hub/index.html`, `hub/model_card.md` (and `scripts/make_model_card.py`),
  `hub/dataset_card.md`.

## Why

The verdict ("verified for our own checkpoint") rests on one training seed: no checkpoint is released, so we trained
seed 0 with the release trainer. The README and the Space say "training-seed variation is not measured". A second
training seed is the one open limitation that local compute can close. The user approved it on 7 Dec 2026:
about 10 hours of local GPU time, no Modal spending.

Seed 0 took 9 h 37 min end to end: training 4 h 09 min (SimpleCrossingS9N3) and 4 h 48 min (BlockedUnlockPickup),
evaluation 82 and 40 min. Expect about the same for seed 1.

## Rules

- **Local GPU only, no Modal.**
  - Every GPU job goes through `LOCAL_GUARD=1`, so `run.sh` launches it with `scripts/local_launch.sh`: its own
    systemd unit, the CUDA cap through `tools/gpu_cap.py`, a host RAM cap and the memory watchdog. Keep the
    defaults that seed 0 used (training: GPU 16 GiB, host 24 GiB; evaluation: GPU 8 GiB, host 16 GiB).
  - Run the driver (`run.sh` itself) in its own unit too, for example
    `systemd-run --user --unit=cvicrl-driver-seed1 --same-dir --collect ...`, with its output in a log file.
  - Check `free -g` before the start and now and then during the run. Stop if available memory drops below
    20 GiB. Do not start a second training job beside the first (both tasks at once gave no gain; *Timing*).
- **Do not change** seed 0's results, logs, figures or verdict, the decision rule, `aggregate.py`, or the training
  and evaluation settings. Seed 1 uses exactly the settings of seed 0, with `SEEDS=1`: `EPOCHS=15`,
  `EVAL_EPOCH=15`, `NUM_STEPS=8000`, the uint8 loader.
- **Keep the training data.** `local/datasets/MiniGrid/*/train_traj-relabel.pkl` must stay until the deadline.
- **Work only in** `papers/2509.23209-cv-icrl/`. The coordinator edits the top `README.md`, `cleanroom/` and
  `dashboard/`. Stage only your own paths (`git add <paths>`, never `git add -A`).
- **Ask the user before:**
  - every Hub or Space upload, with the files that change, diffed against the live repo;
  - pushing to GitHub. List every commit a push would send, as its own step, right before pushing.
- **Do not publish this session's trace**, and do not build tools to export or rewrite it.

## Steps

1. **Before the training starts: fix how seed 1 is reported, and commit it.** Add a short *Second training seed*
   part to the *Decision rule* section, and a row to the *Pre-registration* table once the training has started.
   It should say:
   - Seed 1 is judged by the same gate and the same four cells as seed 0 (`aggregate.py` unchanged), at
     epoch 15 only. If epoch 15 fails the gate, no other epoch is picked.
   - The seed-0 verdict stays as it was pre-registered. The status line and the verdict then report both seeds
     as they come out:
     - gate passes and all four cells hold: "verified for two training seeds of our own (0 and 1)";
     - gate passes but a cell fails: the status names the seed and the cells that fail;
     - gate fails: the status says seed 1 did not pass the gate.

     A failing seed is reported as plainly as a passing one.
   - The comparison between the two seeds is descriptive: each cell's drop for both seeds side by side, and the
     normal arm's AER.
2. **Training and evaluation.** Launch `LOCAL_GUARD=1 SEEDS=1 STAGES="train eval aggregate" ./run.sh` from the
   paper folder inside the driver unit.
   - The data, the pinned author code and the venv are already in place (`STAGES` skips `setup` and `data`).
   - Optional: as for seed 0, the SimpleCrossingS9N3 evaluation may run beside the BlockedUnlockPickup
     training, if memory allows. This saves about an hour.
   - Note the start and end times, and any failed or restarted job, in the README.
3. **Logs and results.** Commit the scrubbed logs (`logs/driver_seed1.log`; `logs/train/seed1_*` and
   `logs/eval/` as for seed 0, memory traces included) and `results/{train,eval}/seed1/`, `results/seed1/`.
   Check the committed files for home paths, the username and the hostname before committing.
4. **README.**
   - *Results*: seed 1 next to seed 0. Keep every seed-0 number.
   - *Verdict* and the status line at the top, by the rule from step 1.
   - The plan item "Optional (user's call): a second training seed", *Deviations* item 7, and the *Timing*
     section (seed 1's actual wall times).
5. **Pages and cards.** Update the sentences that say one seed: `hub/index.html` ("Training-seed variation is not
   measured …", the "seed 0" description), `hub/model_card.md` through its generator, and `hub/dataset_card.md`.
   Keep the pages' shared style block, `<base target="_blank">` and the repro-nav footer, and check the page at
   390 and 1366 px. The explainer (`explainer/`) does not mention the seed count; leave it as it is.
6. **Uploads (each after the user agrees).**
   - **Checkpoints:** the seed-1 epoch-15 checkpoints and their SHA-256. Ask the user where they go: for
     example a new model repo `chans/cvicrl-minigrid-seed1`, or a folder in the dataset
     `chans/cvicrl-minigrid-table11-repro`. The existing repo `chans/cvicrl-minigrid-seed0` stays as it is.
   - **The changed cards.**
   - **The paper Space** `Neurips-2026-MLIntern-Repro/neurips26-repro-2509.23209`.

   Upload with `parent_commit` set and read the files back. Record the new commit ids in the README, then ask
   before pushing.

## Report

- the seed-1 outcome (gate, the four cells, the AER of each arm) next to seed 0, and the wording now in the status
  line;
- wall times, peak memory, and any job that failed or was restarted;
- the README, page and card changes;
- the Hub and Space commit ids, and the git commits;
- anything left out, with the reason. The Trackio dashboard is the coordinator's: say whether seed 1 has training
  curves that could be added there, and where they are.
