Training (calibration) variants: 64, level L1; 8 samples per variant at temperature 1.0; 95% percentile bootstrap CIs over variants (10,000 resamples).

| | base | trained |
|---|---|---|
| mean reward | 0.0284 [0.0102, 0.0521] | 0.4035 [0.2947, 0.5158] |
| share of samples at 1.0 | 0.0254 [0.0078, 0.0488] | 0.3594 [0.2500, 0.4844] |
| greedy mean reward | – | – |
| share cut off at the token limit | 0.873 | 0.000 |
| mean reward of finished completions (n) | 0.2237 (65) | 0.4035 (512) |

Paired difference (trained − base) in mean reward: 0.3750 [0.2699, 0.4832]. Improvement by the pre-registered rule (CI above 0): **yes**.

| breakdown | group | variants | base | trained |
|---|---|---|---|---|
| algorithm | actor-critic | 26 | 0.0230 | 0.4985 |
| algorithm | sarsa | 38 | 0.0321 | 0.3384 |
| normalization | mean | 38 | 0.0474 | 0.6714 |
| normalization | sum | 26 | 0.0006 | 0.0118 |
| next_features | discounted | 38 | 0.0432 | 0.6111 |
| next_features | raw | 26 | 0.0068 | 0.0999 |
| aux | False | 29 | 0.0235 | 0.4433 |
| aux | True | 35 | 0.0325 | 0.3705 |
