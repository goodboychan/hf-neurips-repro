Held-out variants: 258, level L1; 8 samples per variant at temperature 1.0 plus one greedy sample; 95% percentile bootstrap CIs over variants (10,000 resamples).

| | base | trained |
|---|---|---|
| mean reward | 0.0390 [0.0296, 0.0488] | 0.4700 [0.4160, 0.5231] |
| share of samples at 1.0 | 0.0354 [0.0262, 0.0451] | 0.3837 [0.3256, 0.4457] |
| greedy mean reward | 0.1201 | 0.4700 |
| share cut off at the token limit | 0.846 | 0.000 |
| mean reward of finished completions (n) | 0.2528 (318) | 0.4700 (2064) |

Paired difference (trained − base) in mean reward: 0.4310 [0.3828, 0.4810]. Improvement by the pre-registered rule (CI above 0): **yes**.

| breakdown | group | variants | base | trained |
|---|---|---|---|---|
| algorithm | actor-critic | 155 | 0.0337 | 0.4699 |
| algorithm | sarsa | 103 | 0.0469 | 0.4700 |
| normalization | mean | 189 | 0.0530 | 0.6374 |
| normalization | sum | 69 | 0.0005 | 0.0114 |
| next_features | discounted | 140 | 0.0654 | 0.7110 |
| next_features | raw | 118 | 0.0076 | 0.1840 |
| aux | False | 107 | 0.0413 | 0.4095 |
| aux | True | 151 | 0.0373 | 0.5128 |
| paper variant | paper-ac | 1 | 0.0000 | 1.0000 |
| paper variant | paper-sarsa | 1 | 0.2500 | 1.0000 |
