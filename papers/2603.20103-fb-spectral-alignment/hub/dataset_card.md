---
license: mit
tags:
  - reinforcement-learning
  - zero-shot-rl
  - forward-backward-representations
  - successor-features
  - ogbench
  - reproduction
  - neurips2026-repro
  - paper-2603.20103
pretty_name: "Forward-Backward agents on continuous Four-Rooms: 35 runs behind a reproduction of Figure 4 (arXiv 2603.20103)"
---

# Forward-Backward agents on continuous Four-Rooms: checkpoints and evaluations

The 35 training runs, and every evaluation file, behind our reproduction of Figure 4 (a–c) of
[arXiv 2603.20103](https://arxiv.org/abs/2603.20103) (*Spectral Alignment in Forward–Backward Representations via
Temporal Abstraction*), made with the authors' code
([erfi/spectral_alignment](https://github.com/erfi/spectral_alignment), commit
`79454f73f02bb0f16bb21a563cc0e93ec8170462`, MIT license, © 2024 Erfan Azad) and their launcher, unchanged.

- **What you can do with it:** re-test any checkpoint with the authors' `main.py mode=evaluate`, without the
  12 h of training per run; compare FB agents with and without action repetition on the same tasks; or
  recompute every number of the reproduction from the evaluation files alone.
- **Verdict of the reproduction: verified.** k = 10 reaches 0.896 [0.860, 0.932] and k = 1 0.108 [0.080, 0.136]
  (γ 0.95, d 100, 5 seeds, 50 test episodes each, authors' 95% interval); no k = 1 setting over
  d ∈ {25, 100, 400} and γ ∈ {0.9, 0.95, 0.99, 0.999} gets above 0.16. Our k = 1 baseline is below the paper's
  ~0.20. Details: the Space below.
- Submission Space: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103
- Code, run script and full logs: https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2603.20103-fb-spectral-alignment
- Agent trace of the session that made the reproduction (Claude Code, in English): [chans/neurips26-repro-traces · 0b8ca7be.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/0b8ca7be.jsonl)
- Size: about 1.9 GB (70 checkpoints of 25.9 MB, 1.4 MB of evaluation and config files, the result tables and
  figures).

## The runs

Environment: OGBench `pointmaze-rooms-navigate-v0` from the authors' fork (9×9 four-rooms maze, state
observation (x, y), 2-D continuous action, 105 start/goal pairs, 1,000 physics steps per episode, reward 1 at the
goal). Algorithm: FB with an RBF encoder (15×15, σ 2), forward net 2 × [512, 512], backward net and actor
[256, 256], batch 512, 1M agent steps; validation on 20 episodes every 10k steps.

| Folder `rbf__act-rep-K__gamma-G__zdim-D` | k (action repeat) | γ | d (embedding) | Seeds | Mean test return, `model_top_1` |
|---|---|---|---|---|---|
| `rbf__act-rep-10__gamma-0.95__zdim-100` | 10 | 0.95 | 100 | 0–4 | 0.896 |
| `rbf__act-rep-1__gamma-0.95__zdim-100` | 1 | 0.95 | 100 | 0–4 | 0.108 |
| `rbf__act-rep-1__gamma-0.95__zdim-25` | 1 | 0.95 | 25 | 0–4 | 0.128 |
| `rbf__act-rep-1__gamma-0.95__zdim-400` | 1 | 0.95 | 400 | 0–4 | 0.148 |
| `rbf__act-rep-1__gamma-0.9__zdim-100` | 1 | 0.9 | 100 | 0–4 | 0.100 |
| `rbf__act-rep-1__gamma-0.99__zdim-100` | 1 | 0.99 | 100 | 0–4 | 0.160 |
| `rbf__act-rep-1__gamma-0.999__zdim-100` | 1 | 0.999 | 100 | 0–4 | 0.144 |

Trained on one NVIDIA GB10 (aarch64, CUDA 13) with torch 2.14.1+cu130 from the authors' `uv.lock`, up to 10 runs at
a time as clients of an NVIDIA MPS server, 3–4 Dec 2026. All 35 runs ended normally; none was restarted.

## Layout

The folders follow the author repo, so `models/` can be dropped into a checkout of it:

```
models/FBRL/RoomsEnv/<setting>/seed_<S>/<YYMMDD_HHMMSS__pid>/
  model_top_1.zip                      checkpoint with the best validation return (latest on ties); what the paper plots
  last_1000000.zip                     final checkpoint
  config.yaml                          the run's full Hydra config; main.py mode=evaluate reads it from this folder
  evaluations.npz                      validation history: timesteps [101], returns [101, 20], lengths [101, 20]
  test_evaluations__model_top_1.npz    our 50-episode test: returns [50], eps_lens [50], mean_return, std_return, n_eval_episodes
  test_evaluations__last_1000000.npz   the same for the final checkpoint
results/                               tables (results.md, summary.csv, per_seed.csv) and figures
SHA256SUMS                             checksums of every file above
```

The checkpoints are `torch.save` dictionaries of state dicts (`actor_state_dict`, `forwardnet_state_dict`,
`backwardnet_state_dict`, the three optimizer states and `observation_normalizer`); they load with
`torch.load(path, weights_only=True)`, which is how the authors' `FBRL.load` reads them
(`spectral_alignment/algorithms/fbrl.py`). The `model_top_2.zip` files of the runs are not included: no number uses them.

## Re-test a checkpoint

```bash
git clone https://github.com/goodboychan/hf-neurips-repro && cd hf-neurips-repro/papers/2603.20103-fb-spectral-alignment
./run.sh setup                       # author code at the pinned commit, env from the authors' uv.lock
cd external/spectral_alignment
hf download chans/fb-fourrooms-spectral-repro --repo-type dataset --local-dir . \
   --include "models/FBRL/RoomsEnv/rbf__act-rep-10__gamma-0.95__zdim-100/seed_0/*"
WANDB_MODE=disabled .venv/bin/python main.py mode=evaluate \
   load_model_path=$(ls models/FBRL/RoomsEnv/rbf__act-rep-10__gamma-0.95__zdim-100/seed_0/*/model_top_1.zip)
```

The test runs 50 episodes with deterministic actions and the same evaluation seed for every model, and writes
`test_evaluations__model_top_1.npz` next to the checkpoint (keep a copy of the downloaded one to compare). On our
GPU it took 3.5 s for a k = 10 checkpoint and 21 s for a k = 1 checkpoint, and gave returns bit-identical to the
files here.

## Recompute every number without a GPU

The evaluation files alone give every table, the falsification-rule outcome and both figures, in about a second:

```bash
git clone https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103 && cd neurips26-repro-2603.20103
./run.sh reanalyze /tmp/fb           # uses `uv run` with numpy 2.2.6 and matplotlib 3.10.9
```

The Space carries the same evaluation files in `results/eval_files/`. To use a download of this dataset instead,
run from the Space folder (its `logs/train/` names each run's folder):
`python scripts/analyze.py --author-dir <download folder> --log-dir logs/train --out /tmp/fb`.

## License

MIT, like the authors' code that produced these files (`LICENSE` in
[erfi/spectral_alignment](https://github.com/erfi/spectral_alignment): MIT, © 2024 Erfan Azad) and our
repository.
