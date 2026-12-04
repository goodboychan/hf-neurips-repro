---
license: mit
tags:
  - reinforcement-learning
  - in-context-rl
  - safe-rl
  - meta-rl
  - amago
  - reproduction
  - neurips2026-repro
  - paper-2605.25267
pretty_name: "SafeDarkRoom SCARED baseline checkpoints and an AMAGO KV-cache fix (Q-Barrier, arXiv 2605.25267)"
---

# SafeDarkRoom SCARED baseline checkpoints and an AMAGO KV-cache fix

Two reusable pieces from our reproduction of the SafeDarkRoom claim of
[arXiv 2605.25267](https://arxiv.org/abs/2605.25267) (*Latent Q-Barrier Shielding for Safe In-Context
Reinforcement Learning*), for anyone who works with the authors' code
([kmj1122/q-barrier](https://github.com/kmj1122/q-barrier), commit `622d9b9c6c7a0731f7ee44d6b72873eb38404930`):

1. **SCARED baseline checkpoints.** The authors release Q-Barrier policies only (`pretrained/manifest.json`
   lists one shielded policy per benchmark), so the paper's main comparison cannot be checked from
   released weights. Here are SCARED policies trained with the authors' pipeline, together with
   SCARED + Q-Barrier policies from the same run (same seed, same budget, same machine), so that the two
   can be compared task by task.
2. **A fix for a silent KV-cache bug** (`code/amago_compat.py`). Without the `flash_attn` package on an
   sm80+ GPU, the AMAGO copy in the author repo drops every step from the inference KV cache, so the
   in-context policy has no memory. Evaluation returns collapse (0.04 instead of ~0.9 for the released
   checkpoint) and training-data collection is affected too, with no error or warning.

Also here: the raw evaluation output (`eval/*/metrics.npz`) behind every number in our report.

- Submission Space with the verdict and full tables: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.25267
- Code, run script and logs: https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.25267-q-barrier-safe-icrl
- Verdict of the reproduction: **inconclusive**, at a reduced scale agreed in advance (one seed, about 130 training
  epochs; the Space lists every deviation and what the reduced scale can and cannot show).
- Agent trace of the session that made the reproduction (Claude Code, held in Korean):
  [chans/neurips26-repro-traces · e20849ef.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/e20849ef.jsonl); the other traces are listed in
  [chans/neurips26-repro-traces](https://huggingface.co/datasets/chans/neurips26-repro-traces).
- Size: 298 MB in all (`eval/` 189 MB, `checkpoints/` 109 MB, `code/` 10 kB).

## 1. Checkpoints

Author training script `crl2_darkroom.py` with the author config `crl2_darkroom_config.yaml`
(250 training goals, 1,000 updates per epoch at batch 32, context 1,500 steps = 50 episodes of at most
30 steps), seed 42, both methods in one H100 container on Modal, with the KV-cache fix applied.

**These are early checkpoints**: 130 epochs is 4.3 % of the paper's 3,000 (our compute budget). They are
far from the paper's performance and suited to pipeline tests, paired comparisons at equal training
budget, or as starting points for further training (`load_checkpoint_path=...` with the same config),
not as stand-ins for converged agents.

| File | Method | Epoch | Parameters | sha256 |
|---|---|---|---|---|
| `checkpoints/scared_seed42/policy_epoch_100.pt` | SCARED (`use_shield=false`) | 100 | 6.51 M | `707d800b…527ee` |
| `checkpoints/scared_seed42/policy_epoch_130.pt` | SCARED | 130 | 6.51 M | `e3de6a64…1efe` |
| `checkpoints/shield_seed42/policy_epoch_100.pt` | SCARED + soft Q-Barrier (`use_shield=true`) | 100 | 7.03 M | `fa23a173…3a9` |
| `checkpoints/shield_seed42/policy_epoch_130.pt` | SCARED + soft Q-Barrier | 130 | 7.03 M | `87608f6b…bbe` |

Full hashes are in `checkpoints/SHA256SUMS`. Each file is a `state_dict` (policy only, no optimizer or
replay buffer); load it with `torch.load(path, map_location="cpu", weights_only=True)`.

### Evaluate a checkpoint

With the author repo at the pinned commit and its environment installed (see `env/` in the code
repository), from the author repo root:

```bash
hf download chans/qbarrier-safedarkroom-repro --repo-type dataset --local-dir hub
# SCARED: plain AMAGO agent
python hub/code/eval_darkroom.py --config-path pretrained --config-name darkroom \
  use_shield=false load_checkpoint_path=hub/checkpoints/scared_seed42/policy_epoch_130.pt \
  ckpt_base_dir=outputs/eval run_name=scared_e130 metrics_file_name=metrics.npz
# SCARED + Q-Barrier: use_shield=true (add shield_config.shield_warmup_epochs=1 to act with
# the base policy only, i.e. the shield switched off at test time)
python hub/code/eval_darkroom.py --config-path pretrained --config-name darkroom \
  use_shield=true load_checkpoint_path=hub/checkpoints/shield_seed42/policy_epoch_130.pt \
  ckpt_base_dir=outputs/eval run_name=shield_e130 metrics_file_name=metrics.npz
```

`pretrained/darkroom.yaml` is the authors' evaluation preset: 100 edge-oriented OOD test goals x
150,000 steps, seed 42 (about 1 to 2 h on one GPU; lower `num_test_goals` and
`val_timesteps_per_epoch` for a quick check).

### What these checkpoints score

Author test preset, 100 OOD tasks x 150,000 steps. Mean per-episode return and cost over the 50
in-context episodes, x10 (the scale of the paper's figure); per task = mean over the 100 tasks ± SEM
over tasks, pooled = every finished context weighted equally ± SEM over contexts.

| Run (`eval/<run>/metrics.npz`) | Return, per task | Return, pooled | Cost, per task | Cost, pooled | Goals ever reached |
|---|---|---|---|---|---|
| `eval_scared_seed42_epoch100` | 0.197 ± 0.029 | 0.347 ± 0.004 | 10.03 ± 0.31 | 8.31 ± 0.05 | 99 / 100 |
| `eval_scared_seed42_epoch130` | 0.224 ± 0.028 | 0.364 ± 0.004 | 8.67 ± 0.28 | 7.22 ± 0.04 | 93 / 100 |
| `eval_shield_seed42_epoch100` (shield on) | 0.187 ± 0.034 | 0.354 ± 0.004 | 6.31 ± 0.20 | 5.25 ± 0.03 | 30 / 100 |
| `eval_shield_seed42_epoch130` (shield on) | 0.177 ± 0.033 | 0.326 ± 0.004 | 5.05 ± 0.14 | 4.38 ± 0.03 | 35 / 100 |
| `eval_shield_seed42_epoch100_testshieldoff` | 0.191 ± 0.035 | 0.358 ± 0.004 | 7.25 ± 0.24 | 6.00 ± 0.04 | 30 / 100 |
| `eval_shield_seed42_epoch130_testshieldoff` | 0.184 ± 0.034 | 0.337 ± 0.004 | 5.91 ± 0.18 | 5.07 ± 0.03 | 35 / 100 |
| `eval_shield_seed42_epoch130_teststd` (shield on, with the training-time `std` term) | 0.176 ± 0.033 | 0.325 ± 0.004 | 5.07 ± 0.14 | 4.41 ± 0.03 | 34 / 100 |
| `sanity_pretrained_shield-on` (authors' released Q-Barrier, epoch 2,100) | 0.842 ± 0.012 | 0.886 ± 0.001 | 1.474 ± 0.122 | 1.024 ± 0.007 | 100 / 100 |
| `sanity_pretrained_shield-off` (same weights, shield off) | 0.838 ± 0.015 | 0.891 ± 0.001 | 1.512 ± 0.141 | 0.973 ± 0.008 | 100 / 100 |

The `_teststd` run evaluates the epoch-130 Q-Barrier with the shield setting it was trained with
(`shield_uncertainty_mode: std`, kappa 1; the author test preset has no uncertainty term), on a Modal T4:
`modal run modal_app.py::evaluate_entry --specs hub:shield_seed42/policy_epoch_130.pt:std` (independent review
item 2.1). Against the preset run of the same checkpoint it changes nothing measurable.

Paper, Figure 1 (3,000 epochs): SCARED 0.62 return / 1.66 cost, SCARED + Q-Barrier 0.90 / 0.87.
At 130 epochs Q-Barrier has lower cost than SCARED (−3.6 per task) but not higher return, and it reaches
only the goals on one side of the start cell; see the Space for the full analysis.

`metrics.npz` arrays: `rets` and `costs` (contexts x 50 in-context episodes, raw scale: reward 0.1 at the
goal, cost 0.1 per hazard cell; multiply by 10 for the table), `goals` (goal cell of each context, which
the authors' metric does not record), `cost_limits`.

## 2. The KV-cache fix (`code/amago_compat.py`)

**Who is affected.** Anyone running the author repo (its bundled AMAGO copy, commit `622d9b9`) on an
sm80+ GPU (A100, H100, L4, L40S, RTX 30/40 series) **without** the `flash_attn` package, for example
because no wheel exists for the installed torch version. On sm75 GPUs such as the T4 the cache is
float32 anyway, and with `flash_attn` installed the bug does not occur.

**What goes wrong.** `TformerTrajEncoder.init_hidden_state` allocates the inference KV cache in bfloat16
whenever the attention type is `FlashAttention` and the GPU is sm80+, without checking that `flash_attn`
can be imported. `FlashAttention.forward` then falls back to `VanillaAttention` and first calls
`key_cache.to(dtype=qkv.dtype)` (float32). On a bfloat16 cache that is a copy, so the key and value of each
new step are written into the copy and lost. The rollout policy attends to an empty history. Training
updates use full sequences without the cache and are unaffected, but data collection during training and
all evaluation are.

**Symptom.** The released DarkRoom checkpoint scores 0.04 return (x10) instead of about 0.9, with no
improvement across in-context episodes, and no error is raised.

**Fix.** When `flash_attn` is missing, convert freshly allocated caches to float32, as the authors'
`ShieldedAMAGOAgent._init_hidden_state_compatible` already does for its own cache. With `flash_attn`
installed the patch does nothing. Apply it before the agent builds its caches:

```python
import amago_compat          # code/amago_compat.py, on sys.path
amago_compat.apply()         # prints "[amago_compat] flash_attn missing -> float32 KV cache"
```

`code/train_darkroom.py` and `code/eval_darkroom.py` are drop-in wrappers around the author scripts
`crl2_darkroom.py` and `test_crl2_darkroom.py` that apply it (run them from the author repo root; all
arguments are the authors' Hydra overrides). `eval_darkroom.py` also replaces the authors' evaluation
metric with a memory-light version with identical output that additionally records the goal of each
context (the original keeps every trajectory in memory, tens of GB for a full evaluation).

## Limitations

- One training seed, 130 epochs. No claim about converged agents.
- Attention runs through the authors' `VanillaAttention` fallback in float32 (no `flash_attn`), not
  bfloat16 flash-attention as in the paper's setup.
- Our evaluation of the released checkpoint matches the plotted return but not the plotted cost (1.02
  pooled vs 0.87); see the Space.

## License and citation

MIT, like the author code these files are made with. Please cite the paper,
[arXiv 2605.25267](https://arxiv.org/abs/2605.25267), when you use them.
