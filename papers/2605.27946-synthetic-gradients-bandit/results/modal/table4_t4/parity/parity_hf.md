# Parity: Modal Table 4 sweep vs the Hugging Face T4 sweep

- Modal sweep: `table4_t4`; HF runs: `chans/sgprop-mnist-bandit-repro` `ablations/mse/results/20261201-062920_mse_sweep`
- Runs compared: 48 of 48
- Identical evaluations.csv files: 48 of 48
- Largest absolute difference in eval_reward (any step): 0
- Largest absolute difference in mean_squared_l2_error (any row): 0
- Largest absolute difference in the Table 4 MSE (x10^-3, steps 200-1000): 0 (relative 0)

Largest differences by variant:

| variant | reward | Table 4 MSE x10^-3 |
|---|---|---|
| backprop | 0 | 0 |
| sg_fresh10 | 0 | 0 |
| sg_fresh5 | 0 | 0 |
| sg_same | 0 | 0 |

Backprop, seeds 0-2, reward at step 1000:

- this Modal sweep: 0.603 ± 0.012 (seeds: 0.611, 0.618, 0.579)
- drestaputra/sgprop-mnist-table4-repro (Space): 0.603 ± 0.012
- ayodejiades/neurips2026-repro-2605.27946 (dataset; Apple-silicon CPU): 0.550 ± 0.020
- paper Table 4: 0.521 ± 0.02

Unmatched or failed runs:

- none
