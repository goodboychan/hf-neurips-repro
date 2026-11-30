# Note on the driver logs

The per-run train logs (`train_sarsa_seed*.log`, `train_ac_seed*.log`) are the actual
`train.py` stdout of the training runs, and all artifacts they pushed (checkpoints,
config/metrics JSONs) survive in
[chans/transformer-icrl-table1-repro](https://huggingface.co/datasets/chans/transformer-icrl-table1-repro).
Log attribution: `train_sarsa_seed2/0/1/3/4.log` and `train_ac_seed2/0/1.log` come from the
lost training pass; `train_ac_seed3.log` and `train_ac_seed4.log` come from attempt 2, which
trained the two runs the lost pass never started.

The pass that trained **8 of the 10 runs** to K=5000 (all five SARSA seeds and AC seeds 2/0/1)
had its driver log lost: the driver wrote its output to `/work/full.log` inside the HF sandbox
that hosted it (`icrl-table1-hedge`), and the sandbox's ephemeral disk was destroyed when the
sandbox was terminated after the run. Its HF Job log
(https://huggingface.co/jobs/chans/6b0dc7f754072e8b717335b6) contains only the sandbox server
startup line, because the driver's stdout was redirected to the (now destroyed) file rather
than streamed to the job log. The remaining two runs (AC seeds 3/4) were trained by attempt 2,
whose driver log is preserved.

What the preserved logs cover:

- `driver_full_attempt1.log` — attempt 1: all 10 trainings failed with `ModuleNotFoundError`
  (author-code import bug); no checkpoints produced.
- `train_sarsa_seed*.log`, `train_ac_seed2/0/1.log` — the lost training pass (8 of 10 runs; the
  only surviving record of its orchestration is the set of artifacts it pushed and these
  per-run logs).
- `train_ac_seed3.log`, `train_ac_seed4.log` — attempt 2 (the two runs the lost pass never
  started).
- `driver_full_attempt2.log` — attempt 2: re-used the 8 checkpoints from the lost pass, trained
  actor-critic seeds 3/4, ran all 10 closed-loop evaluations, then crashed while building the
  report (`KeyError: 'cosine_cosine_P12'`).
- `driver_full_attempt3-5.log` — re-ran analysis / evaluation reuse / report on the saved
  checkpoints (verdict build, authors' saved-metrics fetch, delta column fix).
- `driver_full.log` — the final pass that produced the published `results/` (re-analysis +
  evaluation reuse + sign-symmetry check with `--skip-train`, on a different machine).
