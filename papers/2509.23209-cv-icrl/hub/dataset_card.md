---
license: cc-by-4.0
tags:
  - reinforcement-learning
  - in-context-rl
  - minigrid
  - reproduction
pretty_name: "CV-ICRL MiniGrid checkpoints and value-token traces (Table 11 reproduction, arXiv 2509.23209)"
---

# CV-ICRL MiniGrid checkpoints and value-token traces

From our reproduction of the Table 11 feedback interventions of
[arXiv 2509.23209](https://arxiv.org/abs/2509.23209) (*Context Value Informed In-Context Reinforcement Learning*).
The authors release their training data and evaluator, but no stage-2 checkpoint
([Bluixe/CV-ICRL](https://github.com/Bluixe/CV-ICRL), commit `8b3b44e85ef652678691dba3c4c0a5912b8f1207`). These are
**our** CV-ICRL policies, trained with the authors' release trainer `train_cv_minigrid.py --method cv` on their
released histories ([datasets/bluixe/CV-ICRL](https://huggingface.co/datasets/bluixe/CV-ICRL), commit
`fefa021a1692670c991f3d63b80412ef2057babc`). They are **not the authors' weights**.

- Submission Space with the verdict and tables: https://huggingface.co/spaces/__SPACE__
- The two seed-0 checkpoints as a model repo, with a model card (loading, evaluation commands, results, limits):
  https://huggingface.co/chans/cvicrl-minigrid-seed0
- Explainer of the experiment for a general audience: https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/cvicrl-explainer
- Code, run script and logs: https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2509.23209-cv-icrl

## Checkpoints

`checkpoints/seed<S>/<task>/epoch_15.pt` for two training seeds, S = 0 and 1. Tasks: `MiniGrid-SimpleCrossingS9N3-v0`
and `MiniGrid-BlockedUnlockPickup-v0`. Settings: author defaults (H 400, 4 layers, 4 heads, 256 dims, 15 epochs,
batch 32, AdamW lr 1e-3, `--seed` 0 or 1), torch 2.7.1+cu128 on one GPU. Seed 0 (2 Dec) gave the reproduction's
pre-registered verdict. Seed 1 (7 Dec) was trained with the same settings and judged by the same rule, with its
reporting fixed before its training; it passes too. SHA-256 in `checkpoints/SHA256SUMS`. Each file is a dict with `model_state_dict`,
`model_config`, `method` (`cv`) and `epoch`. It loads with the authors' evaluator as is:

```bash
python eval_cv_minigrid.py --checkpoint epoch_15.pt --eval-env MiniGrid-SimpleCrossingS9N3-v0 \
  --condition normal --num-envs 20 --num-steps 8000 --seed-start 0 --H 400 --embd 256 --layer 4 --head 4 \
  --torch-seed 0 --output-json normal.json --trace-npz normal.npz
```

Training metrics and the trainer's run manifest (data SHA-256, arguments): `train/seed<S>/<task>/`.

## Evaluation output

`eval/seed<S>/<task>/<arm>.json` (the evaluator's JSON with per-stream episode returns) and `<arm>.npz` (float32
arrays `raw_predictions` and `written_tokens`, shape [8000 steps, 20 streams]: the critic's raw value
prediction and the value token written into the context at each step). Arms: `normal`, `zero`, `frozen`
(`--torch-seed 0`, as Table 11), `normal_ts1` and `normal_ts2` (`--torch-seed` 1 and 2), and `frozen_final`
(exploratory: the frozen token is preset per stream to the normal arm's last written token;
`frozen_final.json.preset.json` holds the values).

| Task | normal | zero | frozen | frozen_final |
|---|---|---|---|---|
| SimpleCrossingS9N3 (paper) | 0.942 ± 0.020 | 0.090 ± 0.152 | 0.286 ± 0.296 | – |
| SimpleCrossingS9N3 (seed 0) | 0.942 ± 0.019 | 0.079 ± 0.138 | 0.293 ± 0.289 | 0.950 ± 0.016 |
| SimpleCrossingS9N3 (seed 1) | 0.945 ± 0.017 | 0.082 ± 0.144 | 0.278 ± 0.321 | 0.949 ± 0.016 |
| BlockedUnlockPickup (paper) | 0.936 ± 0.027 | 0.097 ± 0.124 | 0.241 ± 0.219 | – |
| BlockedUnlockPickup (seed 0) | 0.945 ± 0.015 | 0.054 ± 0.094 | 0.264 ± 0.239 | 0.943 ± 0.017 |
| BlockedUnlockPickup (seed 1) | 0.929 ± 0.040 | 0.140 ± 0.230 | 0.234 ± 0.258 | 0.934 ± 0.034 |

AER, mean ± population SD over 20 streams (environment seeds 0–19), 8,000 steps.
Paths inside the JSON files have the machine prefix replaced by `<repo>`.

`eval/seed0_x86/<task>/`: the same arms with the seed-0 checkpoints, run again on an x86 GPU (Tesla T4, torch
2.6.0+cu124, 4 Dec; the x86 check). Episode returns equal those in `eval/seed0/` in all 240 streams; the raw
predictions differ at float level (at most 1.3e-5). Comparison:
[results_x86/compare.md](https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/2509.23209-cv-icrl/results_x86/compare.md).

## License and attribution

The checkpoints are trained on the authors' training histories, released under CC BY 4.0
([datasets/bluixe/CV-ICRL](https://huggingface.co/datasets/bluixe/CV-ICRL); Zhang, Zhang, Wang, Li and Wen,
*Context Value Informed In-Context Reinforcement Learning*, arXiv 2509.23209). This dataset is released under
CC BY 4.0 too. The author code repository has no license file; no author code is included here.
