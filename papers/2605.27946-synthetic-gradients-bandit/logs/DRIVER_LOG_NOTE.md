# Run history and log inventory

The reported results come from **attempt 3**: one unmodified run of the author's
`ablations/mse/sweep_sg_lr.sh` (all 48 runs, `MAX_RUNS=8`), sweep root
`20261201-062920_mse_sweep`, on a t4-small GPU, 06:29:20–08:20:07 UTC on
2026-12-01, exit 0. Its driver log is `logs/sweep_full.log` in this Space, and
the 48 per-run logs (`run.log`, ~220 KB each) are mirrored here under `logs/`
as `<variant>_seed<seed>_<lr>.log`. The per-run `evaluations.csv` files stay in
the results dataset — [ablations/mse/results/20261201-062920_mse_sweep](https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro/tree/main/ablations/mse/results/20261201-062920_mse_sweep).

## Failed / canceled attempts (logs NOT recoverable)

- **Attempt 1** (sweep root `20261201-015749`): first launch of the sweep; 3 of
  its runs died on a concurrent MNIST-download race (`EOFError` on a truncated
  gz). Canceled; its results were discarded and are not part of the reported
  data. **Its logs were lost with the sandbox that hosted it and are not in the
  dataset.**
- **Attempt 2**: fresh sandbox for a full rerun; the sandbox stopped at its
  6300 s idle timeout mid-sweep. **No results and no logs survived.**
- **A canceled `sgprop-missing` sandbox**: launched to rerun 6 runs that turned
  out to already be complete on the Hub; it changed no run files and produced
  no data.

## Superseded analysis kept for transparency

`.../20261201-062920_mse_sweep/analysis/excluded_runs.csv` in the dataset flags
the last 6 runs — only because an aggregation was executed while the sweep was
still running, before those runs finished. The final re-aggregation
([ablations/mse/analysis_reagg_062920](https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro/tree/main/ablations/mse/analysis_reagg_062920),
0 runs excluded) supersedes it. No run files were modified after completion.
