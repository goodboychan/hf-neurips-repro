---
license: cc-by-4.0
pretty_name: "Reproduction artifacts: Transformer in-context RL, Table 1 (arXiv 2605.05755)"
tags:
- reproducibility
- reinforcement-learning
- in-context-learning
---

# Reproduction artifacts for arXiv 2605.05755

Artifacts from a reproduction of Table 1 (Appendix K.2) of
[Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement](https://arxiv.org/abs/2605.05755),
made with ML Intern for the NeurIPS 2026 reproduction hackathon.

**Verdict: verified.** Retrained from scratch at the pinned author commit, all four effective blocks
(SARSA and actor-critic, P12 and V21) reach |cos| >= 0.99999 against the closed-form constructions at
K = 5000 for all five seeds, increase with K, and match the authors' saved run. In 4 of 10 runs both
blocks converge to the negated construction, which leaves the model output unchanged.

- Submission Space (script, environment, results, logs, verdict): [Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755)
- Code, README and logs on GitHub: [goodboychan/hf-neurips-repro, papers/2605.05755-icrl-transformer-theory](https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory)
- Harbor RL environment built on this reproduction (re-run Table 1 with seed 3, graded against our seed-3 run):
  [Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755)
- Agent traces ([chans/neurips26-repro-traces](https://huggingface.co/datasets/chans/neurips26-repro-traces)):
  [f5a3b010.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/f5a3b010.jsonl) (the ML Intern
  session that made this reproduction), [9f1ce039.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/9f1ce039.jsonl)
  (the Claude Code session that built the Harbor task) and
  [lor-cleanroom-2026-12-02.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/lor-cleanroom-2026-12-02.jsonl)
  (a clean-room re-run on a fresh x86 VM by another agent: all 280 values equal `ours.json`;
  [report](https://github.com/goodboychan/hf-neurips-repro/blob/main/cleanroom/cleanroom_report.md))
- Author code: [harris-liang/Transformer-in-context-RL](https://github.com/harris-liang/Transformer-in-context-RL) at commit `e9ad857a9603f89f69fa47a40bae45d4cc4757db`

## Contents

- `sarsa_seed0` … `sarsa_seed4`, `ac_seed0` … `ac_seed4`: checkpoints at K = 100, 500, 1000 and 5000,
  `metrics.json`, `analysis.json`, loss curves, plots of the learned P and V blocks, the
  `*_checkpoint_5000_control` outputs, and the
  per-run `train.log` and `eval.log`.
- `_logs/`: every driver attempt (failed ones included) and the per-run training logs.
- `ours.json`, `authors_saved_metrics.json`, `results.md`: our cosines next to the authors' saved run and Table 1.
- `verdict.json`, `environment.json`, `runtime.json`, `failures.json`.

## License

CC BY 4.0 for the files in this dataset (checkpoints, results, plots and logs of our runs). The checkpoints were
trained with the authors' code, which is under the MIT license (Copyright (c) 2026 Haodong Liang); our scripts are
MIT-licensed in the GitHub repository above.
