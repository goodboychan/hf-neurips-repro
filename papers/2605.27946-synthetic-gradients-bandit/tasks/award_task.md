# Task: make the 2605.27946 entry easy to judge (Best Reproduction on Modal, Best falsification)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, this folder's `README.md` (in particular
"Modal rerun and 40 seeds", "The kind of problem" and "Falsification script"), `modal_task.md` and this file
before doing anything. Write every message, file and commit in English: the session trace is published as it is.

## Why

The reproduction is finished and the verdict stays as it is (falsified, reward part). This task is about
presentation and re-runnability. Two award categories judge this folder's Space
(`chans/neurips26-repro-2605.27946`):

- **Best Reproduction on Modal**: "the best reproduction whose experiments run on Modal: clean, complete and
  easy to re-run".
- **Best falsification** (judged with Mirendil): "show that a claim does not hold, with experiments that show
  the actual result and a clear explanation of the problem". The rules also ask for "a script that shows the
  problem, and what kind of problem it is".

Judges re-run the code and compare the numbers. Someone opening the Space should see, on the first screen,
the claim, the verdict, the key numbers, one figure, and how to re-run on Modal: commands, time, cost and
the expected output. Today the README is about 500 lines long, and about 15 helper scripts sit at the folder root
next to the entry points.

## Rules

- Do not change results, the decision rule or the verdict. Write no new claims: every sentence in the new
  summary must come from numbers already in the README or the committed result files.
- Ask the user before any Modal spending (give your estimate first), before updating the Space or the
  dataset, and before pushing to GitHub. Commit as you go (this folder only).
- Keep the earlier files (ML Intern's and the Modal session's). Move files, don't delete them, and fix every
  path that refers to a moved file (README, `index.html`, scripts, `modal_app.py`).
- Do not publish this session's trace and do not build tools to export or rewrite it.
- The local GPU is in use by another job. This task needs no GPU, so do not use it.

## Steps

1. **Audit, no changes.** Compare the live Space file list with this folder. Classify the root files as entry
   points (for example `modal_app.py`, `falsify.sh`, `run_all.sh`, `setup.sh`, `env/`) or helpers. Check that
   every path the README and `index.html` mention exists, and note what the Space's first screen shows now.
   Report this to the user as a short list, with the layout you propose.
2. **Layout.** Keep the entry points at the root, move the helpers into `scripts/` and the task briefs into
   `tasks/`, and add a short file index to the README. `modal_app.py` builds its image from files in this
   folder, so check every path it uses. After the move, prove the entry points still work: run the analysis
   scripts locally on the committed CSV files, and run the cheapest Modal check (step 3b) once.
3. **"Re-run on Modal" at the top** of the README and of `index.html`, in three levels:
   - a. No Modal: recompute the tables and the figure from the committed CSV files (CPU, seconds).
   - b. `bash falsify.sh`: backprop against sg_same at the selected SG lr, seeds 0-9. Give the measured time and
     cost, and the table it prints (from `results/modal/quick_cpu2_report.md`).
   - c. Full: Table 4 on T4, the 40 seeds on CPU, and the aggregation. Give the time and cost the README measured
     for each, with the exact commands.

   Name the Modal client version this was tested with. Modal 1.7.0 refuses Python 3.10 images. This image is
   Python 3.12, but run 3b once with the current client (about $0.13, after asking). Record the client version
   and how the output compares with the committed report.
4. **One figure for the falsification.** Per evaluation step from 200 to 1000, plot the paper's
   sgprop-minus-backprop reward gap next to our gap, with its 95% interval, on the test seeds. If it fits on the
   same figure, also show where the paper's gap falls in the distribution of 3-seed subsets. Build it from
   `results/modal/seeds_cpu2/analysis/` with a script in `scripts/`, and put it at the top of the README and
   `index.html`. Use the dataviz skill for the chart.
5. **Summary box at the top**: claim, verdict, key numbers, and the kind of problem in 3 or 4 sentences,
   taken from "The kind of problem". Under it, add a short list "Independent re-runs" with the parity results
   already shown: HF against Modal T4, which match byte for byte, and CPU containers. The coordinating
   session will add the result of a clean-room re-run on a fresh x86 VM later.
6. **Space and GitHub.** Stage the Space folder and show the user the file-list difference against the live
   Space, including old root copies that should go. After the user agrees, upload with
   `HfApi().upload_folder` (`hf upload` fails with 402 on Spaces), with `delete_patterns` for the moved files.
   Check the live page. Commit, then ask before pushing.
