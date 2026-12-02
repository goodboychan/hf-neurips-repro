# Task: reproduce the Table 11 feedback interventions of CV-ICRL (2509.23209)

For a new Claude Code session started in this repo. Read `CLAUDE.md`, this paper's `README.md` (claim,
pinned commits, notes from reading the author code) and this file before doing anything. Write every
message, file and commit in English: the session trace is published as it is.

## Claim and what the release allows

The claim (Table 11): zeroing or freezing the deployed value-token feedback sharply reduces the returns of
the same pretrained CV-ICRL policy. Paper, AER over 20 streams (mean ± population SD), normal / zero / frozen:

| Task | normal | zero | frozen |
|---|---|---|---|
| SimpleCrossingS9N3 | 0.942 ± 0.020 | 0.090 ± 0.152 | 0.286 ± 0.296 |
| BlockedUnlockPickup | 0.936 ± 0.027 | 0.097 ± 0.124 | 0.241 ± 0.219 |

- The authors' intervention evaluator is released (`scripts/run_minigrid_feedback.sh`, `eval_cv_minigrid.py`,
  `e1_minigrid_diagnostics.py`), and so are the stage-2 training histories (Hub dataset `bluixe/CV-ICRL`,
  pinned commit in the README).
- No checkpoint and no validation histories are released. The policy has to be trained by us with the
  release trainer `train_cv_minigrid.py` (stage 1 PPO is not needed: its histories are the released data).
- The claim card asks for the authors' checkpoint ("authentic checkpoint"). We can test the claim's mechanism
  on a policy trained with the authors' code and data, not on their exact weights. Say so in the verdict.

## Rules for this session

- Follow `CLAUDE.md`, in particular the local GPU memory rules. The local machine shares one memory pool
  between CPU and GPU, and this trainer is RAM-heavy (below).
- Ask the user before: long local runs (anything over about 30 min), any Modal spending, creating the
  Space or a Hub dataset, uploading, and pushing to GitHub.
- No Modal by default. The training fits the local machine; Modal only if the user asks for it.
- Do not publish this session's trace and do not build tools to export or rewrite it; the user and the
  coordinating session do that.
- Commit as you go (paths of this paper only); ask before pushing.

## Steps

1. **Read.** The author repo at the pinned commit (clone into `external/`): `train_cv_minigrid.py`,
   `eval_cv_minigrid.py`, `e1_minigrid_diagnostics.py`, `scripts/run_minigrid_feedback.sh`, `dataset.py`
   (`MinigridDataset`), `nets/net.py` (`MinigridMultiheadTransformer`), the README sections "MiniGrid AD and
   CV-ICRL" and "Feedback interventions", and `docs/release_notes.md`. In the paper, find the setup behind
   Table 11 (which checkpoint epoch, H, training budget, evaluator seeds) and note any difference from the
   release defaults (15 epochs, H 400, batch 32, lr 1e-3, seed 0; evaluation 20 tasks, seeds 0-19, 8,000
   steps, `--torch-seed 0`).
2. **Environment** (`env/`). Upstream: Python 3.9.15, torch 2.6.0, numpy 1.23.5, transformers 4.50.3,
   gymnasium 1.1.1, vendored Minigrid / stable-baselines3 / sb3-contrib installed editable. Keep this as the
   pinned x86 environment for judges. The local GPU (GB10, compute capability 12.1, aarch64) may need a newer
   torch build; if so, use one only locally, record both environments, and put the difference under
   *Deviations*. Run the authors' unit tests and smoke run (`pytest -q tests`, `tests/smoke_release.py`) once.
3. **Data.** Download only the two task files (`MiniGrid-SimpleCrossingS9N3-v0`,
   `MiniGrid-BlockedUnlockPickup-v0`, 11.15 GB each) with the authors' `download_data.py` at the pinned
   dataset commit, into a gitignored folder; record the SHA-256 of both files.
4. **Memory.** `MinigridDataset` converts the whole observation array to float32: about 40 GB resident and
   about 60 GB at peak per task. Either run one task at a time with the author loader, or add a wrapper that
   keeps observations as uint8 and converts each batch to float32 (exact, so training is unchanged). If you add
   the wrapper, show on a short run that the first batches give bit-identical losses with and without it.
   Watch `free -g` as `CLAUDE.md` says.
5. **Validation stand-in.** The trainer requires `--val-data`. Use a small file cut from the training
   histories (for example the last 1,000 rows), leave the training file unchanged, and label the validation
   loss as in-sample in every table. Put it under *Deviations*.
6. **Timing.** Time a short training run (for example `--max-batches` on 1 epoch) and one short evaluation
   locally; write the measured speed, the projected time for 2 tasks x 15 epochs and the 3-arm evaluation into
   the README, then ask the user before the full runs.
7. **Decision rule, fixed before any intervention run.** Write it into the README and commit it first, as the
   2605.27946 folder did. A suggestion to adapt:
   - Our normal arm must be close to the paper's (AER at least 0.85 on both tasks); if not, the checkpoint is
     not comparable and the verdict is inconclusive, whatever the interventions do.
   - If it is: for each task and each intervention, the paired difference (intervention minus normal, same
     stream seed) over the 20 streams, with a 95% interval. The claim holds for our checkpoint if both zero and
     frozen lower AER on both tasks with the interval below 0 and a mean drop of at least half the paper's
     (about 0.42-0.43 for zero and 0.33-0.35 for frozen, from the table above). It is falsified if the drops are absent or small.
8. **Runs.** Train seed 0 for both tasks (author settings). Evaluate the Table 11 checkpoint epoch with
   `run_minigrid_feedback.sh` (normal, zero, frozen; keep the JSON and the trace `.npz` with raw critic outputs
   and fed tokens). Check that all 20 streams have completed episodes in every arm.
   - Evaluation noise: repeat the normal arm with 2 more `--torch-seed` values (the claim card asks to
     "calibrate stochastic scoring").
   - If time allows and the user agrees: a second training seed per task, to show how much the result depends
     on the training run.
9. **Write-up.** README: environment, deviations (own checkpoint, validation stand-in, local torch build if
   any), results table next to the paper's, the decision rule and its outcome, token-state checks from the
   trace (raw critic outputs vs fed tokens under each arm), verdict. One end-to-end `run.sh` (download, train,
   evaluate, aggregate) that runs on an x86 CUDA machine with the pinned environment. Then prepare the Space
   (`chans/neurips26-repro-2509.23209`) and a Hub dataset for the checkpoints and evaluation files, and ask the
   user before creating or uploading them.
