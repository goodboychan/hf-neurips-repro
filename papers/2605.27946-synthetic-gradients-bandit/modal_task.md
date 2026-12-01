# Task: Modal rerun and 40-seed test of the Table 4 reward claim (2605.27946)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, this paper's `README.md` and
this file before doing anything.

## Where things stand

- ML Intern reproduced Table 4 with the authors' own sweep script on a Hugging Face T4
  (48 runs, seeds 0-2) plus 21 follow-up runs (entropy 0.0; seeds 3-5). Verdict so far:
  **falsified, reward part**. The gradient-MSE part replicates (about 19x), and the sgprop-5 and
  sgprop-10 rows match the paper within 0.025.
- Over 6 seeds, sg_same and backprop are indistinguishable (gaps +0.035 to -0.050 at steps
  400-1000), while the paper reports sgprop ahead by about 0.08-0.11 with small error bars.
- Per-run outputs of those runs (`evaluations.csv`, `run.log`, manifests) are in the public dataset
  https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro under
  `ablations/mse/results/20261201-062920_mse_sweep/` (Table 4 sweep) and `results/diag_20261201-090908/`
  (follow-up). Scripts that ran there: `setup.sh`, `run_all.sh`, `aggregate.py`, `diag_run.sh`,
  `diag_aggregate.py` in this folder.
- Facts already checked:
  - The author summarizer (`ablations/mse/summarize_sweep.py`) computes the error as an ordinary SEM
    over seeds (`values.sem(ddof=1)`), so the paper's small error bars are not a formula bug.
  - An independent reproduction by another entrant (Space `drestaputra/sgprop-mnist-table4-repro`)
    reports backprop 0.603 ± 0.012 at step 1000 for seeds 0-2, the same as ours (paper: 0.521 ± 0.02).
    A third one exists (`ayodejiades/neurips2026-repro-2605.27946`); check what it reports.
  - Paired per-seed gaps (sg_same minus backprop) over our 6 seeds have a standard deviation of
    0.10-0.18, so about 30-40 seeds are needed for a 95% interval of about ±0.04 on the gap.

## Goal

One piece of work that serves two award categories of the hackathon:

- **Best Reproduction on Modal**: "the best reproduction whose experiments run on Modal: clean,
  complete and easy to re-run." The whole Table 4 sweep plus the extra seeds should run from one
  `modal run` command, fanned out over containers.
- **Best falsification**: "show that a claim does not hold, with experiments that show the actual
  result and a clear explanation of the problem." The rules add: "Falsified claims need proof: a
  script that shows the problem, and what kind of problem it is (for example an error in the paper or
  a bug in the official code)."

The result decides the verdict, not the other way round. If 40 seeds show a real sgprop advantage,
the verdict changes and the README says so.

## Rules for this session

- Follow `CLAUDE.md` (public repo; no hostnames, usernames, home paths, tokens or credit balances in
  any file, log or commit message).
- **Modal budget for this paper: $20 in total**, probes included. As `CLAUDE.md` says: local timing
  run first, cost estimate in the README, then **ask the user before any Modal spending**. Ask again
  after the Modal probe if its measured times change the projection, and stop and ask if the
  projection goes above $20.
- Ask the user before pushing to GitHub, before uploading to the Hub dataset, and before changing the
  public Space `chans/neurips26-repro-2605.27946`. Do not create a new Space.
- Do not publish this session's trace yourself; the user publishes it after a privacy scrub.
- Keep the earlier ML Intern results and their run history in the README; add the new work as a new
  section and update the verdict at the end.

## Steps

1. **Read.** The author code at the pinned commit (`jackyzyb/sgprop` @ `fb5c6e6`):
   `exp-mnist-bandit/ablations/mse/{sweep_sg_lr.sh,train.py,summarize_sweep.py}`, and this folder's
   scripts. Sweep settings that differ from `train.py` defaults: `--policy-entropy-coef 0.01`,
   `--gradient-validation-size 256`, `--reward-eval-size 4000`, `--policy-lr 0.001`,
   `--same-batch-sg-steps 2` for sg_same, `--sg-steps-per-policy-step 5/10` for sg_fresh,
   SG lr in {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}.
2. **Modal app** `modal_app.py` in this folder (top-level imports: `modal` and the standard library
   only; see `CLAUDE.md`).
   - Image: Python 3.12, `torch==2.5.1+cu121`, `torchvision==0.20.1+cu121` and the pins in
     `env/requirements.txt`; author repo cloned at the pinned commit; MNIST downloaded at image build
     time (parallel downloads raced in the first HF attempt).
   - One function call = one `train.py` run with the exact sweep arguments, `--output-dir` on a Modal
     Volume; `run.log` kept for every run, failed ones included; no automatic retries (a failure is
     logged and reported). Per-call timeout.
   - Entry points: `probe`, `table4` (the full author sweep, seeds 0-2, 48 runs), `seeds` (extra seeds),
     `aggregate`, and `quick` (see step 7). Write a manifest per sweep in the author format, so
     `summarize_sweep.py` and our `aggregate.py` run on the Modal output unchanged.
3. **Timing and probe.**
   - Local first: time one backprop and one sg_same run on the local CPU (a separate small venv;
     the CUDA 12.1 wheels do not exist for aarch64, and the local GPU is not needed for this). Write
     the times and a cost projection for runs A and B into the README, then ask the user.
   - Modal probe (at most about $1, after the user's OK): time one backprop, one sg_same and one
     sg_fresh10 run on a T4 container and on a CPU-only container, and run backprop seed 0 twice on the
     same hardware to check determinism.
   - For reference, the HF sweep did 48 runs in 1 h 51 min with 8 runs sharing one T4 small (4 vCPU),
     and 21 backprop/sg_same runs in 25 min with 6 sharing it.
   - Pick the cheaper hardware for the extra seeds, but use **one hardware type for every run that
     enters a comparison**. Update the projection in the README; ask again if it changed.
4. **Run A: Table 4 on Modal (T4).** The full author sweep, seeds 0-2, 48 runs. Compare every run's
   `evaluations.csv` with the HF runs from the dataset (same seed, variant, SG lr) and report the
   largest absolute difference in reward and MSE. Report the comparison with the other entrant's
   seed 0-2 backprop numbers too.
5. **Run B: extra seeds.** backprop and sg_same at all five SG learning rates, seeds 3-39, sweep
   settings unchanged (222 runs). Together with run A this gives 40 seeds for those six settings, on
   one hardware type (if run B uses CPU, also run seeds 0-2 for these six settings on CPU so that all
   40 seeds share it).
6. **Analysis (fix this plan before looking at run B).** Write it into the README before run B starts.
   - For each SG lr and each step 200-1000: mean reward ± SEM over 40 seeds, and the paired gap
     (sg_same minus backprop, same seed) with a 95% t-interval and a bootstrap interval over seeds.
   - Primary test, chosen to favour the claim: select the SG lr on seeds 0-9 with the author
     summarizer's rule (best mean final reward), then estimate the gap on seeds 10-39 only.
   - Decision, applied to the primary test:
     - Upper 95% bound of the gap below the paper's gap (+0.109, +0.111, +0.094, +0.081 at steps
       400-1000) at every step: the paper's advantage is excluded; falsification stands and is
       stronger than before.
     - Lower 95% bound above 0 at steps 400-1000: sgprop does help; change the verdict.
     - Otherwise: report the interval as is ("a smaller advantage cannot be ruled out").
   - Explanation of the problem: resample 3-seed subsets from the 40 seeds and report how often a
     subset shows sgprop ahead of backprop by more than the combined SEMs at every step 400-1000, and
     how the SEMs of 3-seed subsets compare with the paper's. Also report whether the paper's backprop
     and sgprop rows fall inside the range of 3-seed subset means. State the kind of problem in plain
     words, based on the numbers (for example "the reported gap is within the seed-to-seed spread of
     the released code, and the paper's error bars are N times smaller than 3 seeds of this code
     give"). Do not claim a cause that the experiments do not show.
   - MSE: the same 40-seed table for gradient-estimation MSE (the part of the claim that replicates).
7. **Falsification script and judge path.** `falsify.sh` (or the `quick` entry point) runs a small,
   cheap subset that shows the problem (for example backprop and sg_same at the selected SG lr, seeds
   0-9) and prints the gap table. Write its expected runtime and cost into the README. The full
   reproduction is `modal run modal_app.py::table4` plus `::seeds`, then `::aggregate`.
8. **Write-up.** Update this folder's `README.md`: new section "Modal rerun and 40 seeds" (hardware,
   measured cost from `modal billing report`, parity with the HF runs, the 40-seed tables, the
   primary test, the subset resampling, the kind of problem), deviations (seeds beyond the paper's 3),
   the verdict, and the artifacts list. Prepare the Space and dataset updates and ask the user before
   uploading. Commit as you go; ask before pushing.
