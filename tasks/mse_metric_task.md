# Task: what the 2605.27946 gradient-MSE number measures (zero-estimator baseline)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, `README.md` and
`papers/2605.27946-synthetic-gradients-bandit/README.md` before doing anything. Write every message, file and
commit in English: the session trace is published as it is.

## Why

Our page says "falsified (reward part); the gradient-MSE part replicates": at step 1000 sgprop's gradient-estimation
MSE is about 19x below backprop's, as in Table 4. Another entry in this hackathon on the same paper
([ayodejiades/neurips2026-repro-2605.27946](https://huggingface.co/datasets/ayodejiades/neurips2026-repro-2605.27946),
README, "The '18x more accurate' number comes from a flawed measure") argues that the metric rewards small
estimates: the clean target gradient is tiny, so an estimator that always outputs zero gets a lower "MSE" than
sgprop. If that holds on our runs, "the MSE part replicates" is true of the number but says nothing about accuracy,
and the page should say so. Check it on our own runs; do not copy their numbers.

No training is needed. The authors' `ablations/mse/train.py` (pinned `fb5c6e6`, `evaluate_estimators`) writes, for
every run, step, estimator and scope, `mean_squared_l2_error`, `target_gradient_norm`,
`mean_estimator_gradient_norm`, `mean_cosine_similarity` and `mean_sign_agreement` into `evaluations.csv`. The MSE we
and the paper report is `mean_squared_l2_error` at scope `overall`, x10^3 (`scripts/analysis_seeds.py`,
`scripts/aggregate.py`). The target is the same for every validation sample of a run and step
(`exact_clean_target`), so the always-zero estimator's value is exactly `target_gradient_norm**2` at that scope.
Read the code yourself and confirm this before using it. A coordinator spot check on local copies points the same
way as the other entry; compute everything yourself.

## Rules

- **Verdict stays** *falsified (reward part)*. This changes how the MSE part is described, not the reward test. If
  you think the verdict line itself must change beyond the MSE wording, show the user the numbers and ask first.
- Post-hoc analysis: add a row to the *Pre-registration* section (commit, date, "added after the results; raised
  by another hackathon entry"), as the other later analyses have.
- Credit the other entry with a link where the point is made ("raised by another entry in this hackathon, ...;
  checked here on our runs").
- Neutral wording: say what the metric measures and what the numbers show. Do not call the paper's metric
  "flawed"; the paper's statement that sgprop's per-sample MSE is lower is true as defined.
- Do not rewrite the history entries on the page and in the README (*Verdicts as written after each session*,
  "Earlier verdict", "Updated verdict"): they record what was written then. Add a short dated note after them.
- **Leave out** `papers/2603.20103-fb-spectral-alignment/` (its session is running on the local GPU). No Modal, no
  GPU, no long runs; this is seconds of CPU on committed or Hub files. Stage only the files you change
  (`git add <paths>`, never `git add -A` or `git commit -a`).
- **Ask the user before** uploading to the Space or the Hub dataset and before pushing to GitHub. After the Space
  upload, check the page live at 390 px (no sideways scroll) and 1366 px; keep `<base target="_blank">`, the
  `<!-- repro-nav -->` footer and the shared-ui style block unchanged.
- **Do not publish this session's trace** and do not build tools to export or rewrite it.

## Steps

1. **Data.** The per-run `evaluations.csv` files are in the results dataset `chans/sgprop-mnist-bandit-repro` under
   `modal/` (dataset revision `043c5a5ed049fd70fa7f783a81f00a91a2f30572`); `local/modal/` may hold copies. Write
   `scripts/mse_baseline.py` that downloads the needed files at that pinned revision (`allow_patterns`), checks
   them against `local/modal/` copies when present, and writes one small derived CSV per sweep into the committed
   results (per run, step and estimator: reward, squared error, zero-estimator value, estimator norm, target norm,
   cosine, sign agreement, at scope `overall`; per-layer scopes only if you use them). Sweeps: the 40-seed sweep
   `seeds_cpu2` (all SG lrs and backprop) and the Table 4 rerun `table4_t4` (3 seeds). The derived CSV must let a
   reader recompute every number you report without the Hub.
2. **Analysis**, at steps 200-1000, headline at step 1000, sgprop at SG lr 3e-5 (the selected lr), other SG lrs as a
   secondary table:
   - the zero estimator next to backprop's and sgprop's MSE (x10^3), and the ratio of each estimator's MSE to the
     zero estimator's (above 1 means worse than always answering zero);
   - estimator norm against target norm (how much smaller sgprop's estimates are);
   - scale-free agreement with the target: mean cosine and sign agreement, sgprop against backprop. Inside an
     sg_same run both estimators are evaluated on the same samples and target, so compare them paired by run
     (mean difference and 95% t-interval over the 40 seeds); also compare with the backprop runs;
   - say plainly what the logged columns cannot give (for example the MSE after the best rescaling needs
     E||g||^2 and E<g, t>, which are not logged); do not add training runs to get them.
3. **README** (paper folder): a section "What the MSE number measures" with the tables, the command and the
   credit; reword the current lines that say "the gradient-MSE part replicates" (top verdict line, status line,
   *Results* MSE paragraph, *Verdict*, the summary near the end) so they say the number reproduces and what it
   does and does not show. Keep the claim card's own rule text; state under it which part of the rule holds.
4. **Figure and page.** `scripts/plot_mse.py`: add the zero estimator to the step-1000 MSE figure (SVG and PNG,
   caption with the source files) and change its title, which now reads "the part that replicates". Update
   `hub/index.html` to match: the verdict line, the summary box (keep its layout), the MSE paragraph, and a short
   new section with the numbers. If `scripts/recompute_from_csv.py` can regenerate the new derived outputs from
   committed files, add them to its list and update the "N of N outputs match" text; if not, say why in the README.
5. **Other places.** The top `README.md` paper table says "gradient-MSE part replicates" (line 27): tell the
   coordinator the new wording in your report rather than editing the top README. Check the dataset card
   `hub/dataset_card.md` for the same phrase and update it; ask before uploading the card.
6. **Report.** List what changed (files, commits), the headline numbers (step 1000: zero estimator, backprop,
   sgprop MSE; cosine sgprop vs backprop with interval), every upload (repo, commit id), and anything left open.
