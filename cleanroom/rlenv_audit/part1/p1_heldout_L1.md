Held-out variants: 258, level L1; 8 samples per variant at temperature 1.0 plus one greedy sample; 95% percentile bootstrap CIs over variants (10,000 resamples).

| | base | trained |
|---|---|---|
| mean reward | 0.0339 [0.0249, 0.0438] | 0.4700 [0.4160, 0.5231] |
| share of samples at 1.0 | 0.0291 [0.0199, 0.0388] | 0.3837 [0.3256, 0.4457] |
| greedy mean reward | 0.1669 | 0.4700 |
| share cut off at the token limit | 0.848 | 0.000 |
| mean reward of finished completions (n) | 0.2230 (314) | 0.4700 (2064) |

Paired difference (trained − base) in mean reward: 0.4360 [0.3865, 0.4876]. Improvement by the pre-registered rule (CI above 0): **yes**.

| breakdown | group | variants | base | trained |
|---|---|---|---|---|
| algorithm | actor-critic | 155 | 0.0310 | 0.4699 |
| algorithm | sarsa | 103 | 0.0384 | 0.4700 |
| normalization | mean | 189 | 0.0461 | 0.6374 |
| normalization | sum | 69 | 0.0006 | 0.0114 |
| next_features | discounted | 140 | 0.0525 | 0.7110 |
| next_features | raw | 118 | 0.0119 | 0.1840 |
| aux | False | 107 | 0.0378 | 0.4095 |
| aux | True | 151 | 0.0312 | 0.5128 |
| paper variant | paper-ac | 1 | 0.1250 | 1.0000 |
| paper variant | paper-sarsa | 1 | 0.3757 | 1.0000 |
