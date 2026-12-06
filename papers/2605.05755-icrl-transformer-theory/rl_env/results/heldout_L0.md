Held-out variants: 258, level L0; 8 samples per variant at temperature 1.0; 95% percentile bootstrap CIs over variants (10,000 resamples).

| | base | trained |
|---|---|---|
| mean reward | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| share of samples at 1.0 | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| greedy mean reward | – | – |
| share cut off at the token limit | 1.000 | 0.896 |
| mean reward of finished completions (n) | – (0) | 0.0000 (214) |

Paired difference (trained − base) in mean reward: 0.0000 [0.0000, 0.0000]. Improvement by the pre-registered rule (CI above 0): **no**.

| breakdown | group | variants | base | trained |
|---|---|---|---|---|
| algorithm | actor-critic | 155 | 0.0000 | 0.0000 |
| algorithm | sarsa | 103 | 0.0000 | 0.0000 |
| normalization | mean | 189 | 0.0000 | 0.0000 |
| normalization | sum | 69 | 0.0000 | 0.0000 |
| next_features | discounted | 140 | 0.0000 | 0.0000 |
| next_features | raw | 118 | 0.0000 | 0.0000 |
| aux | False | 107 | 0.0000 | 0.0000 |
| aux | True | 151 | 0.0000 | 0.0000 |
| paper variant | paper-ac | 1 | 0.0000 | 0.0000 |
| paper variant | paper-sarsa | 1 | 0.0000 | 0.0000 |
