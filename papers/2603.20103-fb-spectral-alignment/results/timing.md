| Set | Runs side by side | k | s / grad step (upper bound) | Validation s (step 0 / 10k) | Projected 1M-step run (h) | GPU util % | CPU cores / run | RSS GiB / run (max) | GPU MiB / run (max) | Min available RAM GiB | Other GPU processes (max) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n4 | 4 | 1 | 87.2 ms | 24 / 22 | 24.9 | 91 | 1.00 | 1.79 | 381 | 88 | 2 |
| n4 | 4 | 10 | 88.2 ms | 3 / 4 | 24.6 | 91 | 1.00 | 1.79 | 381 | 88 | 2 |
| n1_k1 | 1 | 1 | 43.1 ms | 10 / 10 | 12.3 | 79 | 0.99 | 1.78 | 381 | 78 | None |
| n1_k10 | 1 | 10 | 11.9 ms | 2 / 2 | 3.4 | 44 | 0.96 | 1.79 | 381 | 109 | 1 |
| n4_mps | 4 | 1 | 19.2 ms | 11 / 10 | 5.6 | 90 | 0.98 | 1.77 | 381 | 108 | 1 |
| n4_mps | 4 | 10 | 19.8 ms | 2 / 2 | 5.6 | 90 | 0.98 | 1.77 | 381 | 108 | 1 |
| n8_mps | 8 | 1 | 33.5 ms | 13 / 10 | 9.7 | 96 | 0.99 | 1.77 | 381 | 100 | 1 |
| n8_mps | 8 | 10 | 33.8 ms | 3 / 3 | 9.5 | 96 | 0.99 | 1.77 | 381 | 100 | 1 |
| n1_k1_r2 | 1 | 1 | 16.4 ms | 9 / 10 | 4.8 | 33 | 0.94 | 1.79 | 381 | 113 | 0 |

Projected wall time with P runs side by side (waves = ceil(runs / P), each as long as the slowest run of the set; 'other GPU processes' counts processes that are not our runs: in the _mps sets the 1 is our own MPS server (61 MiB); in n1_k10 it was an idle resident process):

| Set | P | h per run | runs per hour | Group A (10) | Group B (10) | Group C (15) | All 35 | Other GPU processes (max) |
|---|---|---|---|---|---|---|---|---|
| n4 | 4 | 24.9 | 0.16 | 75 h | 75 h | 100 h | 224 h | 2 |
| n1_k1 | 1 | 12.3 | 0.08 | 123 h | 123 h | 184 h | 429 h | not recorded |
| n1_k10 | 1 | 3.4 | 0.30 | 34 h | 34 h | 50 h | 117 h | 1 |
| n4_mps | 4 | 5.6 | 0.71 | 17 h | 17 h | 23 h | 51 h | 1 |
| n8_mps | 8 | 9.7 | 0.83 | 19 h | 19 h | 19 h | 48 h | 1 |
| n1_k1_r2 | 1 | 4.8 | 0.21 | 48 h | 48 h | 72 h | 168 h | 0 |
