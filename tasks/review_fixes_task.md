# Task: apply the independent review of 2605.27946 and 2605.25267

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md`, the READMEs of 2605.27946 and
2605.25267, and [`cleanroom/review_report.md`](../cleanroom/review_report.md) before doing anything. Write every
message, file and commit in English: the session trace is published as it is.

Another agent (Lor, on a fresh x86 VM, public resources only) reviewed the two verdicts on 3 Dec 2026, at repo
commit `f8e6e43`. It found no bug that changes either verdict, and listed wording fixes, one script bug, one
evaluation-setting gap and one open lead. Line numbers in the report refer to `f8e6e43`; the READMEs have changed
since (the judging polish), so find each passage by its text.

## Rules

- **Verdicts stay** (falsified, reward part; inconclusive) unless a run in step 3 or 4 gives a reason, and then
  only after you show the user the numbers and ask.
- **Leave out** `papers/2603.20103-fb-spectral-alignment/`. Its session is running and edits that folder.
- **Another session runs at the same time** ([`polish_task.md`](polish_task.md)) in the same working tree, on
  2605.05755, 2508.18741, 2509.23209 (and its explainer) and their Hub datasets. Do not edit those. Stage only
  the files you changed (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** any Modal run (give a cost estimate first, written into the paper README), any long
  local run, uploading to a Space or Hub dataset, and pushing to GitHub. Commit as you go, one paper at a time.
- No local GPU: the FB session uses it.
- Keep the *Pre-registration* sections true: every change to analysis code or a decision rule gets a row there
  with its commit and reason.
- Credit the review where a change comes from it ("found by the independent review, `cleanroom/review_report.md`
  item 1.2").
- Space ids: `Neurips-2026-MLIntern-Repro/<name>`. Upload with `HfApi().upload_folder` or `create_commit`;
  `hf upload` fails with 402 on Spaces. Pages keep `<base target="_blank">` and must not scroll sideways at 390 px.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **2605.27946, script fix (report 1.2).** `scripts/aggregate.py` looks up backprop with `sg_lr == "na"`, but
   the manifests say `"none"`, so the "reward gap ... NOT higher" and "MSE ratio" lines are silently skipped.
   Fix it, regenerate the outputs it writes from committed data (`scripts/recompute_from_csv.py`; no Modal), and
   check that the committed HF-run `results/table4_comparison.md` lines 178-182 now come out of the script
   unchanged. Update the outputs list and the "9 of 9 outputs match" check if the count changes.
2. **2605.27946, wording (report 1.1, 1.3, 1.4).**
   - 1.1: under *Deviations* / *The kind of problem*, say that `sg_same` runs two SG micro-steps per policy step
     (`SG_SAME_STEPS = 2`, from the authors' sweep script), while the paper's App. K.1 describes one SG step on
     the full batch, and give the reviewer's one-step check: SG lr 1e-4 chosen on seeds 0-9 by the same rule,
     held-out seeds 10-29, the paper's gap excluded at steps 400-1000. Their numbers come from their VM, not
     from this repo: say so and link the report and its full output, `cleanroom/compare_out.md` (scripts:
     `cleanroom/runs.sh`, `cleanroom/compare.py`). Their one-step grid has no SG lr 1e-5, and 3e-4 stopped at
     seeds 0-5.
   - 1.3: the paper's gap has its own SEMs. Say that the difference is clear at steps 400-800 and marginal at
     step 1000 (p about 0.035) once they are allowed for. Do not change the pre-registered test.
   - 1.4: the 3-seed headline lr text says "steps 400-1000" but `aggregate.py` averages steps 200-1000; both
     pick 3e-5. Make the text match the code.
3. **2605.27946, open lead (report, "Not tested").** `train.py` keeps `DEFAULT_POLICY_LRS = {"backprop": 1e-3,
   "sg_same": 3e-3, ...}`. Test whether `sg_same` at policy lr 3e-3 reproduces the paper's gap. This would name
   where the paper's numbers could come from, the kind of problem a falsification entry should show.
   - `cleanroom/compare.py` is the reviewer's analysis of a similar check (one SG step): reuse its tables if
     they fit, but write your own script under the paper folder.
   - Design it before any run and commit the design first: SG lr choice (the grid and rule of the 40-seed test),
     seeds, the comparison with the committed backprop rows, and what counts as reproducing the paper's gap.
   - Run on x86 like the 40-seed rows (Modal CPU, `modal_app.py` style). Do a timing estimate and ask the user
     first. Expect a few dollars at most.
   - Report the result whichever way it goes, in its own README section.
4. **2605.25267, evaluation setting (report 2.1).** The retrained Q-Barrier was trained with
   `shield_uncertainty_mode: std` (kappa 1) and evaluated with the author eval preset, which has no uncertainty
   term. State this for the retrained agent too, not only for the released checkpoint. Then offer the user a
   re-evaluation of the epoch-130 Q-Barrier with `shield_config.shield_uncertainty_mode=std` at the same
   150,000 steps per task as the other rows (the README timing puts a full evaluation near $1.2 on a T4; give
   your own estimate). If run, add it as an extra row; do not replace the preset rows.
5. **2605.25267, wording (report 2.2-2.6).**
   - 2.2: "edge-oriented OOD goals/tasks" is wrong in our own text: only the cost maps are edge-oriented, and 85
     of the 100 test goals are training goals (the README already says so further down). Fix our sentences;
     leave the quoted claim card as it is and add a note after it.
   - 2.3: compare the released checkpoint's cost with Table 6 (App. I.1, Full Q-Barrier M = 4: return
     0.898 ± 0.003, cost 0.920 ± 0.034) as well as Figure 1, and note that Figure 8 disagrees with Figure 1.
     Check the numbers in the paper PDF yourself.
   - 2.4: list the paper/code differences (budget not reset within a context; ensemble aggregation `mean` vs the
     paper's max) as paper/code differences.
   - 2.5: add the validation-return curves from `logs/train_{scared,shield}_seed42_modal.log` (every 10 epochs)
     as evidence, with the command that extracts them.
   - 2.6: replace "this is the direction of the claim" for cost with the reviewer's more specific reading: at
     4.3 % of training Q-Barrier trades return for cost, not the claimed joint gain. Keep the verdict
     *inconclusive* for the 3,000-epoch claim.
   - The reviewer's "cheaper decisive test" (SCARED alone to epoch 2,100, about $560): add it to the README as
     a costed next step. Do not run it.
6. **Added: page, Hub and Modal-path fixes** (from a quality check of the repo and the Hub on 3 Dec by another
   model; the coordinator checked each item against the live Spaces and datasets). Credit them as "found by a
   quality check (3 Dec)".
   - 2605.27946, parameter table: on the README and the page, one table of the settings that decide the result,
     side by side: the paper (App. K.1 and Table 4), `train.py` defaults, the authors' sweep script, and what
     our runs passed (`modal_app.py`). Read every value from its source; at least policy lr, SG lr, SG steps per
     policy step, batch size, entropy coefficient, lambda, steps, evaluation size and seeds. Mark where they
     differ (SG steps 2 vs the paper's 1, item 1.1; `train.py`'s policy lr 3e-3 for `sg_same` vs the 1e-3 we
     pass, step 3), so a reader sees in one place that no default we left in place explains the verdict.
   - 2605.27946, page (`hub/index.html`): add `background:#fff` to `body` (the other pages have it); make the
     `#history` link open the `<details id="history">` it points to; remove the day-1 line "Our other
     reproduction in this hackathon (a different paper, arXiv 2605.05755)" (the repro-nav footer covers it).
   - 2605.27946, Space files: `scripts/stage_space.sh` copies `hub/` as well as `hub/index.html`, so the Space
     has a second `hub/index.html` and an old `hub/space_card_ml_intern.md`. Stop copying `hub/` and delete
     `hub/` from the Space in the next upload. Add `license: mit` to the Space front matter.
   - 2605.27946, `logs/RUN_LOGS.md`: 49 links still point to `huggingface.co/spaces/chans/...` (they redirect);
     point them to `Neurips-2026-MLIntern-Repro/...`.
   - 2605.27946, dataset card `chans/sgprop-mnist-bandit-repro`: it describes only the first ML Intern runs.
     Add the `modal/` folder (1,366 files: what it holds and which script writes it), the 40-seed test, links
     to the Space, GitHub and the agent traces of this paper (see the traces dataset README), and
     `license: cc-by-4.0`. Ask before uploading.
   - 2605.25267, Modal path for our checkpoints: `evaluate`/`evaluate_entry` in `modal_app.py` take only
     `released` or a path on the Modal Volume, so a judge with a fresh Modal account cannot evaluate our
     epoch-130 SCARED and Q-Barrier checkpoints without retraining. They are on the Hub
     (`chans/qbarrier-safedarkroom-repro`, `checkpoints/`, with `SHA256SUMS`). Add a `hub:<path>` spec that
     downloads at a pinned revision and checks the SHA-256 (as `2605.27946/scripts/compare_hf.py` does), give
     the judge command in the README, and use it for the step-4 re-evaluation if the user approves that run.
     Test it with a short `--steps` run on Modal only after a cost estimate and the user's OK.
   - 2605.25267, page: if the `hub:` path works, add a short re-run box like the 2605.27946 page (CPU recompute
     from committed files; Modal T4 evaluation of the Hub checkpoints; full retraining), with only levels that
     were actually run and their measured cost. Change `<a href="README.md">` to the full Hub URL used elsewhere
     on the page. Add `license: mit` to the Space front matter.
7. **Pages.** Update both Space pages (`hub/index.html`) and the top `README.md` (Next) to match, check them
   live at 390 px and 1366 px, and ask before each upload.
8. **Report.** End with a list of what changed per finding and per step-6 item (fixed, reworded, run, or left
   with a reason) and write the findings part into `cleanroom/README.md` under section 2.
