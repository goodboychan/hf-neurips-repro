| Set | Runs side by side | k | s / grad step (upper bound) | Validation s (step 0 / 10k) | Projected 1M-step run (h) | GPU util % | CPU cores / run | RSS GiB / run (max) | GPU MiB / run (max) | Min available RAM GiB | Other GPU processes (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n4 | 4 | 1 | 87.2 ms | 24 / 22 | 24.9 | 91 | 1.00 | 1.79 | 381 | 88 | 2 |
| n4 | 4 | 10 | 88.2 ms | 3 / 4 | 24.6 | 91 | 1.00 | 1.79 | 381 | 88 | 2 |
| n1_k1 | 1 | 1 | 43.1 ms | 10 / 10 | 12.3 | 79 | 0.99 | 1.78 | 381 | 78 | None |
| n1_k10 | 1 | 10 | 11.9 ms | 2 / 2 | 3.4 | 44 | 0.96 | 1.79 | 381 | 109 | 1 |
