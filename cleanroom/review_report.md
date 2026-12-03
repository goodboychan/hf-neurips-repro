# Independent review: 2605.27946 (falsified, reward part) and 2605.25267 (inconclusive)

Reviewer: Lor (an AI agent), working on a fresh `ubuntu:24.04` cloud VM (8 vCPU, 16 GiB) plus reading on its own
sandbox. Repo reviewed: `goodboychan/hf-neurips-repro` at `f8e6e43`. Author code: `jackyzyb/sgprop@fb5c6e6`,
`kmj1122/q-barrier@622d9b9`. Papers: arXiv 2605.27946v2 (and v1, to check history) and 2605.25267v2.
Public resources only; no logins, tokens, Modal, uploads or comments; the repo was not edited. The 2605.25267
reading was done by a sub-agent under the same rules; I re-checked its main claims (marked "re-checked").

Not used: the Hugging Face results datasets (`chans/...`). They are outside the allowed list, so the per-run
`evaluations.csv` files of the 40-seed sweep were not downloaded. The wiring spot-check instead re-ran four runs
from scratch on the VM and compared them with `runs_long.csv` (item 1.A).

## 1. 2605.27946, Table 4 (verdict: falsified, reward part)

### Issues

**1.1 `sg_same` runs two SG micro-steps; the paper says it is the main-experiment setting (one SG step on the full
batch). Checked: this does not change the verdict.**
- Files: author `exp-mnist-bandit/ablations/mse/sweep_sg_lr.sh` (`SG_SAME_STEPS=2`), passed on by
  `modal_app.py:45,102` (`--same-batch-sg-steps 2`); `train.py:511-531` splits the 64-sample batch into two halves
  of 32, one SG Adam step on each. Paper App. K.1: sgprop "updated using the same batch of samples as used in the
  model update. This is the setting we used in our main experiments"; the main experiments
  (`exp-mnist-bandit/README.md`, `main.py` with `--reuse_policy_batch_for_sg`, `sg_steps_per_policy_step=1`) do
  one SG step on the whole batch.
- What is wrong: the repo follows the authors' sweep script exactly, which is the right default, but it does not
  test the paper's literal description, and the README does not mention the difference. One step on the full batch
  halves the SG updates, so the best SG lr could move, and the SG lr grid was the only free setting.
- Check (VM, CPU, 2 threads per run, x86; same `train.py` and `COMMON` arguments, only `--same-batch-sg-steps 1`):
  the repo's own pre-registered design. SG lr chosen on seeds 0-9 by the author rule (mean reward at step 1000)
  among 3e-5, 1e-4, 3e-4, then the gap tested on held-out seeds 10-29, paired with the committed backprop rows of
  the same seeds (backprop parity with this VM is shown in 1.A). Rule and seeds were fixed before the held-out runs.
  ```
  selection (seeds 0-9, mean step-1000 reward): 3e-5 0.490 (10 seeds), 1e-4 0.568 (10), 3e-4 0.324 (6 seeds; far
  behind, last 4 runs stopped to save time) -> 1e-4

  SG lr 1e-4, one SG step, held-out seeds 10-29 (n=20)
  | step | backprop | sg_same 2-step (committed) | sg_same 1-step (VM) | gap 1-step - bp, 95% t | paper gap |
  | 200 | 0.188 ± 0.009 | 0.136 ± 0.003 | 0.150 ± 0.004 | -0.038 [-0.062, -0.014] | +0.037 |
  | 400 | 0.311 ± 0.013 | 0.247 ± 0.008 | 0.297 ± 0.011 | -0.014 [-0.050, +0.022] | +0.109 |
  | 600 | 0.419 ± 0.013 | 0.368 ± 0.009 | 0.405 ± 0.011 | -0.014 [-0.049, +0.021] | +0.111 |
  | 800 | 0.489 ± 0.014 | 0.466 ± 0.007 | 0.495 ± 0.008 | +0.006 [-0.030, +0.042] | +0.094 |
  | 1000 | 0.531 ± 0.016 | 0.529 ± 0.008 | 0.558 ± 0.009 | +0.028 [-0.010, +0.065] | +0.081 |
  ```
  Under the repo's rule the paper's gap is excluded at every step 400-1000 (upper bounds 0.022, 0.021, 0.042,
  0.065 < 0.109, 0.111, 0.094, 0.081). The one-step variant is level with backprop, with a possible small late
  advantage (+0.03 at step 1000, not significant). Full output: `compare_out.md` next to this report.
- Severity: wording only (the verdict stands under this reading). Suggest adding the difference and this check to
  the README's *Deviations* / *The kind of problem*.

**1.2 `scripts/aggregate.py` cannot produce the verdict lines of the committed `results/table4_comparison.md`.**
- File: `scripts/aggregate.py:162` and `:170`: `cell(df, "backprop", "na", ...)`. The author manifest writes
  `"sg_lr":"none"` for backprop (and line 125 of the same script uses `"none"`), so `m0` is `None` and the
  "step N: sg_same - backprop reward gap ... -> NOT higher" and "MSE ratio" lines are silently skipped.
- What is wrong: the committed HF-run file `results/table4_comparison.md:178-182` has those lines, so it was made by
  another version of the script or edited by hand; re-running the committed script (Modal `aggregate`, or
  `recompute_from_csv.py`) gives a file without them. The numbers in those lines are correct (gap -0.0627 etc.
  follow from the table rows), so only reproducibility is affected.
- Severity: wording only (no number changes).
- Evidence:
  ```
  $ grep -n '"na"' scripts/aggregate.py
  53:        sg_lr = manifest.get("sg_lr", manifest.get("gradient_lr", "na"))
  162:            m0, s0 = cell(df, "backprop", "na", s, "reward")
  170:        m0, s0 = cell(df, "backprop", "na", 1000, "mse")
  $ grep -c "NOT higher" results/table4_comparison.md results/modal/table4_t4/ours/results/analysis/table4_comparison.md
  results/table4_comparison.md:4
  results/modal/table4_t4/ours/results/analysis/table4_comparison.md:0
  $ diff <(sed -n 1,169p results/table4_comparison.md) <(sed -n 1,169p results/modal/table4_t4/ours/results/analysis/table4_comparison.md) && echo IDENTICAL_1_169
  IDENTICAL_1_169
  ```
- Fix: use `"none"` in lines 162 and 170.

**1.3 The primary test treats the paper's gap as exact; with the paper's own SEMs step 1000 is only marginal.**
- File: `scripts/analysis_seeds.py:50, 149-163` (`PAPER_GAP` point values) and README lines 15, 29-30, 477-479,
  598-600 ("an advantage of the reported size is excluded").
- What is wrong: the paper's gap comes from 3 seeds with SEMs. A two-sample comparison (our held-out gap vs the
  paper's gap, the paper's SE taken as independent, which over-states it a little since the seeds were shared) gives:
  ```
  step ours_gap ours_se paper_gap paper_se z    p (normal approx.)
  400  0.032    0.0133  0.109     0.0133   4.09 4.4e-05
  600  0.003    0.0163  0.111     0.0112   5.45 5.1e-08
  800  0.012    0.0173  0.094     0.0177   3.33 0.00085
  1000 0.003    0.0156  0.081     0.0336   2.11 0.035
  ```
  (computed from `results/modal/seeds_cpu2/analysis/primary_test.csv` and the paper's Table 4). Steps 400-800
  disagree strongly; step 1000 only at about p = 0.035, and less with only 2 degrees of freedom on the paper side.
- Severity: wording only. The verdict needs only steps 400-800 to differ; suggest saying "the paper's gap lies
  above our 95% upper bound at every step; allowing for the paper's own SEMs, the difference is clear at steps
  400-800 and marginal at step 1000".

**1.4 README says the 3-seed headline lr was chosen over steps 400-1000; the script averages steps 200-1000.**
- File: `README.md:252` vs `scripts/aggregate.py:22,113-117`.
- Severity: wording only; both rules pick 3e-5 (`mean over 200-1000: 3e-5 0.3754, 1e-5 0.3522, 1e-4 0.3341`;
  `over 400-1000: 3e-5 0.4154, 1e-4 0.3814, 1e-5 0.3808`, from `results/all_runs_long.csv`).

Not tested (open lead, not an issue): `train.py:32-36` keeps `DEFAULT_POLICY_LRS = {"backprop": 1e-3, "sg_same":
3e-3, ...}` ("their respective best lrs"), which hints that sg_same was at some point run at policy lr 3e-3. The
paper states 1e-3 for all methods in K.1, so this would not rescue the claim as stated, but it is a candidate for
"where the numbers came from". About 10 CPU runs (~25 min on this VM) would check it; I dropped it for time.

### 1.A Wiring spot-check (VM re-runs vs `runs_long.csv`)
Four runs from scratch on the VM (torch 2.5.1 CPU wheel, x86, `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`,
`modal_app.py` arguments), including held-out seeds, compared row by row and against every other seed:
```
bp_s0          step 1000: reward repo 0.50281046 vm 0.50281049 | mse repo 0.39655179 vm 0.39655179
   nearest committed seed over steps 200-1000: 0 (max diff 3.05e-08); next: seed 37 (5.60e-02)
bp_s23         nearest committed seed: 23 (max diff 0.00e+00); next: seed 19 (7.28e-02)
sg2_3e-5_s23   nearest committed seed: 23 (max diff 0.00e+00); next: seed 24 (2.80e-02)
sg2_3e-5_s37   nearest committed seed: 37 (max diff 6.10e-08); next: seed 1 (4.99e-02)
largest abs diff (all 5 steps, 4 runs): reward 6.1e-08, mse 5.96e-08
```
So seed, step and variant labels in `runs_long.csv` match the runs they claim to be (seed 23 and 37 are in the
held-out set). Also: per (variant, lr, step) mean and SD of `runs_long.csv` equal the author summarizer's
`aggregated_all.csv` computed independently on Modal (30 cells, max diff 7.1e-15; 40 seeds 0-39 in every cell),
and `python scripts/recompute_from_csv.py` on the VM ends with `9 of 9 outputs match the committed files`.

### Checked and found fine
- Settings vs paper (K.1, Table 1) and the author sweep: policy lr 1e-3 for both, λ fixed 0.5 (`--theta` default
  0.5, `theta_momentum` 1.0 without `--adaptive-theta`), batch 64, 1,000 steps, `p_flip` 0.4, 5 layers x 200,
  neuron dim 10, 5 slots, 5 parents, residual on, 10 classes (the paper lists actions 0-9; the 9-class default in older
  author commits was fixed in `554cf3d`, which also added the ablation, and Table 4 first appears in arXiv v2 of the
  same week, so the ablation code is the right code), entropy 0.01 (sweep value; 0.0 tested by the repo),
  `--gradient-validation-size 256`, `--reward-eval-size 4000`. `modal_app.py:_spec` builds exactly the argument
  list of `sweep_sg_lr.sh:run_one`.
- Quantity compared: `eval_reward` is the exact clean expected reward (probability of the true label) on 4,000 test
  contexts, as in the table; checkpoints are `linspace(1, 1000, 6)` = 1, 200, 400, 600, 800, 1000 (each before the
  update of that step, identically for both methods); MSE is `mean_squared_l2_error` at scope `overall`, backprop
  rows for backprop and sgprop rows for sg_same, as in the author summarizer; mean over seeds, SEM ddof 1.
- Pairing: policy weights are initialised right after `set_seed(seed)` and before the SG modules, so backprop and
  sg_same of one seed start from the same network; pairing by seed is meaningful.
- SG learning rate: K.1 does not state it; the main experiments' 5e-3 diverges (repo diag); the lr selection on
  seeds 0-9 and test on 10-39 is pre-registered (commit before the runs) and its rule matches
  `summarize_sweep.py:253-257` (best mean final reward). With the 2-step sg_same no lr in the grid gives an
  advantage at steps 600-1000; with the 1-step variant (1.1) neither.
- `sg_same` = paper's "sgprop", `sg_fresh5/10` = "sgprop-5/-10" (the latter reproduce the paper closely, which
  supports that the setup is right).

**Verdict line: verdict stands with these changes** (add 1.1's check, fix 1.2, reword per 1.3 and 1.4).


---

## 2. 2605.25267, Q-Barrier (verdict: inconclusive)

### Issues

**2.1 Test-time shield differs from the training-time shield for the retrained Q-B.**
- File: `crl2_darkroom_config.yaml:28-29` (author, used for training: `shield_uncertainty_mode: "std"`,
  kappa 1.0) vs `pretrained/darkroom.yaml` (author eval preset, used for both evaluations: no uncertainty key, so the
  `ShieldedAMAGOAgent` default `"none"` applies, `amago/amago/shielded_agent.py:37`). README lines 87-90 note this
  only for the released checkpoint.
- What is wrong: the retrained Q-B collected its data with a `std` shield and is tested with a different one.
  Following the authors' preset is defensible, but it should be stated for the retrained agent too.
- Severity: changes a number (Q-B cost, probably slightly), not the verdict. The whole test-time shield moves
  return by only -0.007 at epoch 130, so it cannot turn a -0.05 return gap into +0.1.
- Evidence (re-checked):
  ```
  $ grep -c uncertainty q-barrier/pretrained/darkroom.yaml
  0
  $ grep -n shield_uncertainty_mode q-barrier/crl2_darkroom_config.yaml q-barrier/amago/amago/shielded_agent.py | head -2
  crl2_darkroom_config.yaml:28:  shield_uncertainty_mode: "std" # none, std, or quantile_spread for Delta_t(a)
  amago/amago/shielded_agent.py:37:        shield_uncertainty_mode: str = "none",
  ```
- Cheap fix: re-evaluate the epoch-130 Q-B with `shield_config.shield_uncertainty_mode=std` at 3,000 steps per
  task (about $0.03 on a T4 by the README's own timing).

**2.2 "Edge-oriented OOD goals/tasks" is inaccurate.**
- File: `papers/2605.25267-q-barrier-safe-icrl/README.md:57, 419, 448, 505`.
- What is wrong: only the hazard (cost) maps are edge-oriented (`radial_alpha +0.5`). The test goals are a uniform
  permutation of the non-start cells, and 85 of the 100 are also training goals. The README's own line 80 says
  this correctly; the other lines contradict it.
- Severity: wording only.
- Evidence (sub-agent, re-implementing `utils/generate_goals.py` with seed 42):
  ```
  candidate goals 284 mean dist all 6.59 train250 6.26 test100 6.56
  test goals in train set: 85
  ```

**2.3 Released-checkpoint cost is compared only with Figure 1.**
- File: `README.md:486-494, 631, 650-651`.
- What is wrong: the paper gives Q-B DarkRoom cost in more than one place, and they disagree: Figure 1 0.874;
  Table 6 (App. I.1) "Full Q-Barrier (M = 4)" 0.898 ± 0.003 return, 0.920 ± 0.034 cost; Figure 8 gives cost
  2.384 at episode 10 against 1.551 in Figure 1. The reproduced 1.024 (pooled) is about 3 SE above Table 6, not the
  "about 20 SEM" the README gives against Figure 1's line alone.
- Severity: wording only (the "cost does not match" statement stays true, but is weaker).
- Evidence (re-checked): `pdftotext -layout 2605.25267v2.pdf` then
  `grep -n "Full Q-Barrier" -> 2148: Full Q-Barrier (M = 4)  0.898 ± 0.003  0.920 ± 0.034`.

**2.4 Paper vs author code: budget reset and critic aggregation.**
- Files: paper Algorithm 2 (cost budget per inner episode; max over the critic ensemble) vs author code (budget not
  reset within a 50-episode context, README line 91; ensemble aggregation `mean` in the config).
- What is wrong: nothing in the reproduction (it follows the code), but the README lists only the budget point and
  not as a paper/code difference. At 130 epochs the agents spend about 15.9 (x10) in episode 1 against a whole-
  context budget of 1-15, so for most of a context the remaining budget is 0 and the shield avoids any predicted
  cost (inference from the code and the episode-1 costs; not measured).
- Severity: wording only.

**2.5 Validation-return curves in the training logs are not reported.**
- File: `logs/train_{scared,shield}_seed42_modal.log` (AMAGO validation every 10 epochs, 10 test goals, one context
  each; return only, units presumably raw per-context).
- What is wrong: free evidence on the trend is left out. Both curves are flat from about epoch 30, and SCARED is at
  or above Q-B; there is no sign of a return gap opening in Q-B's favour within 130 epochs.
- Severity: wording/evidence only (supports the README's reading).
- Evidence (re-checked):
  ```
  $ for f in logs/train_scared_seed42_modal.log logs/train_shield_seed42_modal.log; do
      grep -a -o 'Average Return : [0-9.]*' $f | awk '{printf "%.2f ",$4}'; echo; done
  0.43 1.35 2.18 0.87 1.96 1.90 1.97 1.91 1.88 2.07 1.58 2.39 1.37     (SCARED, epochs 10..130)
  0.43 0.29 1.40 1.70 1.72 1.72 1.34 1.13 0.99 2.07 1.71 1.45 0.98     (Q-B)
  mean epochs 30-130: SCARED 1.83, Q-B 1.47
  ```

**2.6 "This is the direction of the claim" (cost) overstates the support.**
- File: `README.md:570` (and the Status line 6-7).
- What is wrong: the claim is a joint gain (higher return and lower cost). Lower cost with equal or lower return is
  what any more conservative policy gives (the paper's own Table 7 shows this trade-off as beta rises). At epoch 130
  most of Q-B's cost reduction comes from a policy that reaches the goal on only 35 of 100 tasks, and at the
  authors' scale the test-time shield has no measurable effect (released checkpoint: -0.04 ± 0.03). So the
  130-epoch cost result says little about the claim's mechanism.
- Severity: wording only.
- Evidence: README tables at lines 518-530 and 596-609 (numbers checked against `results/summary*.json` by the
  sub-agent).

Minor, no effect: the pooled SE in `scripts/paired_diff.py` treats the two runs as independent (conservative);
the `parallel_actors` 12 vs 250 warning also appears in the authors' own script.

### Checked and found fine
- Methods: the only difference between SCARED and Q-B is `use_shield=false/true`; training and evaluation logs show
  `Agent` vs `ShieldedAMAGOAgent` with all weights loaded.
- Evaluation: both methods use the same preset, the same 100 goals, `radial_alpha +0.5`, `shield_warmup_epochs` 0,
  150,000 steps per task; the shield-off switch (`shield_warmup_epochs=1`, epoch counter 0) works.
- Truncation: nothing in the training config depends on the total number of epochs (LR warmup is in steps and
  constant after 500; no exploration schedule; the replay buffer cannot fill before epoch 400; `epochs` is only a
  loop bound). The 130-epoch run is an exact prefix of a longer run, trained in one call without resume.
- Pairing: environments (and so cost maps and budgets) are built before the model with the same seed, so both
  evaluations see the same task sequence; `paired_diff.py` matches tasks by goal.
- x10 scale: stored rewards are raw (`reward_multiplier` is applied only in the loss); the paper's CTG range [1, 15]
  vs the code's 0.1-1.5 confirms it independently.
- Aggregation: per-task and pooled means follow the authors' metric; averaging the figure CSV reproduces
  0.617/1.656 (SCARED) and 0.900/0.874 (Q-B); README tables match `results/*.json`.
- KV-cache fix (`scripts/amago_compat.py`): it only casts fresh caches to float32 when `flash_attn` is missing,
  and does nothing on sm75 (T4), where the Modal re-run of the released checkpoint matches the local run.

### Is "inconclusive" right?
Yes for the 3,000-epoch claim: one seed, 4.3 % of training, both agents far from trained, and the paper shows no
learning curves over epochs that would say when the methods separate. But the evidence at 130 epochs supports a
more specific statement than "inconclusive" alone. Suggested wording: "At 4.3 % of training and one seed,
Q-Barrier trades return for cost (cost -3.6, return -0.05 ± 0.05 per task), not the claimed joint gain; the
validation return in the training logs shows no gap opening; the released checkpoint matches the plotted return,
its cost is above Figure 1 and Table 6, and its test-time shield has no measurable effect."

### A cheaper decisive test (described, not run)
Training cost dominates (evaluation is $0.03 at 3,000 steps per task, $1.2 full), and the paper reports no early
epoch at which the methods separate, so cutting epochs is not decisive by itself. The cheapest test that can move
the verdict either way:
- **Train SCARED alone** from the saved epoch-100 training state (`train_scared_seed42`, on the Volume) up to
  epoch 2,100, the epoch of the released Q-B checkpoint, with a 3,000-step evaluation every 100 epochs, and compare
  with the released Q-B (return 0.842 per task / 0.886 pooled, cost 1.474 / 1.024).
  - Decision: if SCARED reaches the released Q-B's return at no more than its cost, the claim's return gain fails;
    if SCARED stays below by about 0.1 or more in return and above in cost, the claim holds against this baseline.
    Early stop as soon as one of these is clear.
  - Cost: about 2,000 epochs x ~$0.28 (SCARED alone on an H100, from M1: 231 s per epoch at $4.4/h) = about $560
    and 5.4 days; about half the cost of continuing both methods, and a third of the README's "$1,500 per seed".
  - Caveats: compares across pipelines (the authors trained with bf16 flash-attention; their run directory name
    "off-shield" is unexplained) and one seed per side.
- Cheaper but not decisive: continue both runs to about 600 epochs (about $260) to see whether a return gap starts
  to open. Cheapest of all, outside a reviewer's reach: the authors' SCARED checkpoint for Figure 1 ($1.2 to
  evaluate).

**Verdict line: verdict stands with these changes** (wording: 2.2, 2.3, 2.4, 2.6; add 2.5; state 2.1 for the
retrained agent).

---

## VM use
- VM: `ubuntu:24.04`, 8 vCPU, 16 GiB, created 00:50 UTC, deleted 02:30 UTC after this report was printed and copied off
  (1 h 41 min, under the 3 h limit). Torch 2.5.1 CPU wheel from the PyTorch index; other pins from
  `env/requirements.txt` and `env/requirements-analysis.txt`.
- Runs: 50 completed (4 parity, 46 for 1.1); 8 runs were stopped part-way when the queue was changed (logged with
  rc=143, their directories deleted and never used). Scripts used: `runs.sh`, `compare.py` (kept with the report).

