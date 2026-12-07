---
license: cc-by-4.0
library_name: pytorch
pipeline_tag: reinforcement-learning
tags:
  - reinforcement-learning
  - in-context-rl
  - minigrid
  - transformer
  - reproduction
  - neurips2026-repro
  - paper-2509.23209
datasets:
  - bluixe/CV-ICRL
__MODEL_INDEX__
---

# CV-ICRL MiniGrid policies, training seed 0 (our training, not the authors' weights)

The first public checkpoints of a **CV-ICRL** policy (*Context Value Informed In-Context Reinforcement Learning*,
[arXiv 2509.23209](https://arxiv.org/abs/2509.23209)), for two MiniGrid tasks: `MiniGrid-SimpleCrossingS9N3-v0` and
`MiniGrid-BlockedUnlockPickup-v0`. The authors release their code, their training data and an evaluator, but no
trained checkpoint.

**These are our checkpoints, not the authors'.** We trained them with the authors' release trainer
(`train_cv_minigrid.py --method cv`, [Bluixe/CV-ICRL](https://github.com/Bluixe/CV-ICRL) at commit
`8b3b44e85ef652678691dba3c4c0a5912b8f1207`) on the authors' released training histories
([datasets/bluixe/CV-ICRL](https://huggingface.co/datasets/bluixe/CV-ICRL) at commit
`fefa021a1692670c991f3d63b80412ef2057babc`), as part of a reproduction of the paper's Table 11. On both tasks they
give returns close to the paper's Table 11 under all three value-token arms (below).

- Paper: [arXiv 2509.23209](https://arxiv.org/abs/2509.23209)
- Reproduction write-up, verdict and logs (submission Space): https://huggingface.co/spaces/__SPACE__
- Explainer for a general audience: https://huggingface.co/spaces/__EXPLAINER__
- The same checkpoints with every evaluation trace: [datasets/__DATASET__](https://huggingface.co/datasets/__DATASET__)
- Code, run script and logs: [GitHub, papers/2509.23209-cv-icrl](__GITHUB__)
- Agent trace of the Claude Code session that built this model repo and the explainer: [chans/neurips26-repro-traces · dd6129c0.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/dd6129c0.jsonl)

## Quick start

1. Get the authors' code at commit `8b3b44e` and its Python 3.9 environment: the model class is theirs ([commands](#load-the-checkpoint)).
2. Download and check the files: `hf download __MODEL__ --local-dir cvicrl-ckpt`, then `sha256sum -c SHA256SUMS` in that folder.
3. Load one: `ckpt = torch.load("cvicrl-ckpt/MiniGrid-SimpleCrossingS9N3-v0/epoch_15.pt", map_location="cpu", weights_only=True)`, then `MinigridMultiheadTransformer(ckpt["model_config"]).load_state_dict(ckpt["model_state_dict"])`.
4. Score it with the authors' `eval_cv_minigrid.py`, @@card_test_streams@@ streams × @@card_test_steps@@ steps, normal arm, on CPU (about @@card_test_eval_seconds@@ s): AER **@@card_test_aer@@** (SD @@card_test_aer_sd@@ over the streams, success rate @@card_test_success@@) in both of our runs of the [card's commands](#evaluate-with-the-authors-evaluator), on an @@card_test_arch@@ CPU. Other hardware can sample other actions, so expect a value close to it.

## What the model does

CV-ICRL is a causal transformer that plays a task it has never seen and gets better *while it plays*, by reading its own
recent history from its context (in-context reinforcement learning). The weights are fixed during play. Each context position holds what the agent saw (the 7×7×3 MiniGrid view), the action it took
and a **value token**: the model's own running estimate of how well it can do. The model has two heads: action logits and a value
prediction (the critic). At deployment the critic's raw prediction v̂<sub>t</sub> goes through a running maximum,
m<sub>t</sub> = max(m<sub>t−1</sub>, v̂<sub>t</sub>) with m<sub>−1</sub> = 0, and m<sub>t</sub> is written back into the context as the next value token.

## Files

| File | Task | SHA-256 |
|---|---|---|
| `MiniGrid-SimpleCrossingS9N3-v0/epoch_15.pt` | SimpleCrossingS9N3 | `@@sc_ckpt_sha@@` |
| `MiniGrid-BlockedUnlockPickup-v0/epoch_15.pt` | BlockedUnlockPickup | `@@bup_ckpt_sha@@` |

`SHA256SUMS` lists both; the files are byte-identical to `checkpoints/seed0/<task>/epoch_15.pt` in
[datasets/__DATASET__](https://huggingface.co/datasets/__DATASET__). Each file is a plain PyTorch dict:
`model_state_dict` (66 tensors), `model_config`, `method` (`"cv"`) and `epoch` (15). It loads with
`torch.load(..., weights_only=True)`.

## Training data and settings

- **Data**: the authors' stage-2 training histories, one file per task (`MiniGrid/<task>/train_traj-relabel.pkl`; SHA-256
  SimpleCrossingS9N3 `@@sc_data_sha@@`, BlockedUnlockPickup `@@bup_data_sha@@`, both equal to the
  authors' manifest). Each holds 400-step histories collected with the paper's stage-1 PPO checkpoints; the value token in
  the data is the evaluated return of the PPO checkpoint that produced the history. Range of value tokens in the training data:
  SimpleCrossingS9N3 @@sc_train_min@@–@@sc_train_max@@, BlockedUnlockPickup @@bup_train_min@@–@@bup_train_max@@.
- **Trainer**: the release `train_cv_minigrid.py --method cv` with its defaults: context H @@train_H@@, @@train_layer@@ layers,
  @@train_head@@ heads, @@train_embd@@ dims, @@train_num_epochs@@ epochs, batch @@train_batch_size@@, AdamW lr @@train_lr@@, training seed @@train_seed@@;
  loss = action cross-entropy + value MSE. Epoch 15 is the released checkpoint (fixed before evaluation; the paper does
  not say which epoch Table 11 used).
- **Validation**: the release has no validation histories, so the last 1,000 rows of each training file stand in
  (in-sample). Final loss per token, train / validation: SimpleCrossingS9N3 @@sc_train_loss@@ / @@sc_val_loss@@,
  BlockedUnlockPickup @@bup_train_loss@@ / @@bup_val_loss@@.
- **Hardware**: one local GPU (NVIDIA GB10, aarch64), torch 2.7.1+cu128 (no aarch64 CUDA wheel of the authors' torch 2.6.0
  exists). Training used our uint8 data loader (below), which gives bit-identical batches.

## Results: Table 11 value-token interventions

Release evaluator `eval_cv_minigrid.py`, @@n_streams@@ streams (environment seeds 0–19), @@n_steps@@ steps per stream with the context
and the write-back state kept across episodes, `--torch-seed 0`. The authors' MiniGrid keeps a stream's layout fixed across its
episodes, so each stream is one maze that the policy learns in context. AER = mean return of the completed episodes of a
stream, then mean ± population SD over the @@n_streams@@ streams. A MiniGrid episode that reaches the goal returns
1 − 0.9 × (steps taken / step limit); a timeout returns 0.

- **normal**: the running maximum m<sub>t</sub> is written back (the deployed method);
- **zero**: 0 is written at every step;
- **frozen**: the first value max(0, v̂<sub>0</sub>) is written at every step;
- **frozen_final** (our exploratory control, not in the paper): each stream's token is held from step 0 at the value the
  normal arm had written at its last step.

__RESULTS_TABLE__

Paired over the @@n_streams@@ stream seeds, zeroing lowers AER by @@sc_drop_zero@@ (SimpleCrossingS9N3) and
@@bup_drop_zero@@ (BlockedUnlockPickup), and freezing by @@sc_drop_frozen@@ and @@bup_drop_frozen@@
(mean drop [95% t interval]). Every one of the @@n_streams@@ streams drops in every cell. Our pre-registered rule called the
claim **@@verdict@@**. The normal arm repeated with `--torch-seed` 0 / 1 / 2 gives
@@sc_noise_ts@@ (SimpleCrossingS9N3) and @@bup_noise_ts@@ (BlockedUnlockPickup).
The `model-index` metadata above holds the AER means of these checkpoints.

## Load the checkpoint

The model class is the authors' `MinigridMultiheadTransformer` (`nets/net.py`). It is not copied here: the author
repository has no license file. Get it at the pinned commit and build a Python 3.9 environment with the authors'
pins (CPU build of torch shown; on an x86 CUDA machine use `--index-url https://download.pytorch.org/whl/cu124` instead):

<!-- card-test: setup -->
```bash
git clone https://github.com/Bluixe/CV-ICRL.git
cd CV-ICRL
git checkout 8b3b44e85ef652678691dba3c4c0a5912b8f1207
uv venv --python 3.9.15 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
uv pip install --python .venv/bin/python -r requirements.txt pandas==2.2.3 cloudpickle==3.1.1 huggingface_hub==0.36.0
uv pip install --python .venv/bin/python --no-deps -e ./Minigrid -e ./stable-baselines3 -e ./stable-baselines3-contrib
```

`pandas` and `cloudpickle` are needed by the vendored stable-baselines3, which the author requirements leave out.
Download the checkpoints into the author checkout and check them:

<!-- card-test: download -->
```bash
.venv/bin/hf download __MODEL__ --local-dir cvicrl-ckpt
(cd cvicrl-ckpt && sha256sum -c SHA256SUMS)
```

Load one and run a forward pass (from the `CV-ICRL` folder, so that `nets` imports):

<!-- card-test: load -->
```bash
.venv/bin/python - <<'EOF'
import torch
from nets.net import MinigridMultiheadTransformer

ckpt = torch.load("cvicrl-ckpt/MiniGrid-SimpleCrossingS9N3-v0/epoch_15.pt", map_location="cpu", weights_only=True)
model = MinigridMultiheadTransformer(ckpt["model_config"])
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()
print(ckpt["method"], "epoch", ckpt["epoch"], f"{sum(p.numel() for p in model.parameters()):,} parameters")

# context of one step: observation [batch, steps, 3, 7, 7], action ids [batch, steps], value tokens [batch, steps, 1]
x = {"context_states": torch.zeros(1, 1, 3, 7, 7),
     "context_actions": torch.zeros(1, 1, dtype=torch.long),
     "context_rewards": torch.zeros(1, 1, 1)}
with torch.no_grad():
    logits, value = model(x)
print("action logits", tuple(logits.shape), "value", tuple(value.shape))
EOF
```

## Evaluate with the authors' evaluator

A short run on CPU: @@card_test_streams@@ streams, @@card_test_steps@@ steps, normal arm. It writes the evaluator's JSON (per-stream episode returns,
AER) and a trace of the raw value prediction and the written token at every step.

<!-- card-test: eval -->
```bash
OMP_NUM_THREADS=4 .venv/bin/python eval_cv_minigrid.py \
  --checkpoint cvicrl-ckpt/MiniGrid-SimpleCrossingS9N3-v0/epoch_15.pt --eval-env MiniGrid-SimpleCrossingS9N3-v0 \
  --condition normal --num-envs 2 --num-steps 200 --seed-start 0 --torch-seed 0 \
  --H 400 --embd 256 --layer 4 --head 4 --device cpu \
  --output-json short/normal.json --trace-npz short/normal.npz
```

We ran every command above, word for word, in a fresh folder: first with a local copy of these files in place of the
download, before they were uploaded, then again after the upload, with the download from the Hub. The short evaluation
took **@@card_test_eval_seconds@@ s** on @@card_test_threads@@ threads of an @@card_test_arch@@ CPU with torch @@card_test_torch@@, start-up included
(@@card_test_hub_eval_seconds@@ s in the second run, while other jobs were using the machine's CPU); loading and the forward
pass took @@card_test_load_seconds@@ s.

The Table 11 setting is @@n_streams@@ streams × @@n_steps@@ steps per arm. Run it on a GPU: it took 7 to 14 minutes per arm and task on
ours. Different hardware samples different actions, so expect AER close to, not identical with, the table above.

**x86 check:** these two files, downloaded from this repo, were evaluated again in every arm above on an x86 GPU
(Tesla T4, torch 2.6.0+cu124, the authors' version), and the episode returns of all @@x86_streams_total@@ streams equal ours, so
every AER in the table is the same (verdict *@@x86_verdict@@*; first value prediction within @@x86_v0_max_diff@@ of
ours; [comparison](__GITHUB__/results_x86/compare.md)).

```bash
for task in MiniGrid-SimpleCrossingS9N3-v0 MiniGrid-BlockedUnlockPickup-v0; do
  for arm in normal zero frozen; do
    .venv/bin/python eval_cv_minigrid.py --checkpoint cvicrl-ckpt/$task/epoch_15.pt --eval-env $task \
      --condition $arm --num-envs 20 --num-steps 8000 --seed-start 0 --torch-seed 0 \
      --H 400 --embd 256 --layer 4 --head 4 --device cuda \
      --output-json table11/$task/$arm.json --trace-npz table11/$task/$arm.npz
  done
done
```

Each JSON's `aggregate.aer_mean` and `aggregate.aer_std` are the AER mean and population SD over the streams. Our
[`scripts/aggregate.py`](__GITHUB__/scripts/aggregate.py) applies the decision rule and the token-state checks, and
[`scripts/eval_frozen_at.py`](__GITHUB__/scripts/eval_frozen_at.py) runs the frozen_final control.

## Retrain with less RAM: the uint8 loader

The author loader (`dataset.MinigridDataset`) converts a task's whole observation array to float32 when it loads; we measured
@@parity_rss_author@@ GiB peak RSS on the SimpleCrossingS9N3 file. Our
[`scripts/train_uint8.py`](__GITHUB__/scripts/train_uint8.py) runs the author trainer unchanged except for that one
class: observations stay uint8 in RAM and each sample is converted to float32 when it is drawn
(@@parity_rss_uint8@@ GiB peak RSS). uint8 to float32 is exact, and no random number is drawn in the loader, so training is
the same. We checked it on @@parity_batches@@ batches: every loss, the metrics file and every tensor of the saved checkpoint are
bit-identical ([`results/loader_parity.json`](__GITHUB__/results/loader_parity.json)). To retrain both tasks
end to end (download of the two 11 GB training files, training, every evaluation arm, aggregation; x86 CUDA machine,
64 GB RAM is enough):

```bash
git clone https://github.com/goodboychan/hf-neurips-repro.git
cd hf-neurips-repro/papers/2509.23209-cv-icrl
./run.sh                      # LOADER=uint8 is the default; LOADER=author uses the author loader
```

## Limits

- **Not the authors' weights.** Our training run with their trainer and data; the trainer is itself a new-run
  implementation in the release, not the archived one. The paper's own checkpoints may behave differently.
- **One training seed here, two in the reproduction.** These are the seed @@train_seed@@ checkpoints, and every number above is theirs. A
  second training seed (seed 1), trained and evaluated the same way, passes the same pre-registered rule: normal AER @@s1_sc_normal@@
  (SimpleCrossingS9N3) and @@s1_bup_normal@@ (BlockedUnlockPickup), zeroing lowers AER by @@s1_sc_drop_zero@@ and @@s1_bup_drop_zero@@,
  freezing by @@s1_sc_drop_frozen@@ and @@s1_bup_drop_frozen@@. Its checkpoints (SHA-256 `@@s1_sc_ckpt_sha8@@…` and `@@s1_bup_ckpt_sha8@@…`) and traces are in
  [datasets/__DATASET__](https://huggingface.co/datasets/__DATASET__) under `checkpoints/seed1/` and `eval/seed1/`. Two seeds do
  not estimate the variation between training seeds.
- **The written token goes above the training range.** Under normal write-back the token rises to @@sc_normal_final_token@@ / @@bup_normal_final_token@@
  (SimpleCrossingS9N3 / BlockedUnlockPickup, mean over streams at the last step), above the highest value token in the training data
  (@@sc_train_max@@ / @@bup_train_max@@) in all @@n_streams@@ streams; @@sc_frac_above@@ / @@bup_frac_above@@ of all evaluation steps feed a token above that range. The
  policy works well there, but it is run outside the values it was trained on.
- **What the token does.** In our exploratory frozen_final control, a constant high token held from step 0 does as well as
  normal write-back: AER @@sc_frozen_final@@ against @@sc_normal@@ (SimpleCrossingS9N3) and @@bup_frozen_final@@ against
  @@bup_normal@@ (BlockedUnlockPickup). On these checkpoints the level of the token matters more than continued write-back.
- **Evaluator.** The release evaluator names an archived evaluator commit that is not public, so parity with the
  evaluator behind the paper's numbers cannot be checked. The training-time validation loss is in-sample.

## License and citation

Released under **CC BY 4.0**, like the training data it was trained on: *CV-ICRL* training histories by Wenhao Zhang, Shao Zhang,
Xihuai Wang, Yang Li and Ying Wen ([datasets/bluixe/CV-ICRL](https://huggingface.co/datasets/bluixe/CV-ICRL), CC BY 4.0).
No author code is included; the author repository has no license file. Please cite the paper:

```bibtex
@article{zhang2025cvicrl,
  title   = {Context Value Informed In-Context Reinforcement Learning},
  author  = {Zhang, Wenhao and Zhang, Shao and Wang, Xihuai and Li, Yang and Wen, Ying},
  journal = {arXiv preprint arXiv:2509.23209},
  year    = {2025}
}
```
