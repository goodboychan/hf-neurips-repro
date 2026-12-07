| Task | Arm | Paper AER | Ours AER (mean ± pop. SD) | Episodes/stream | Paired drop vs normal [95% CI] | Rule |
|---|---|---|---|---|---|---|
| SimpleCrossingS9N3 | normal | 0.942 ± 0.020 | 0.945 ± 0.017 | 438.1 | – | – |
| SimpleCrossingS9N3 | zero | 0.090 ± 0.152 | 0.082 ± 0.144 | 26.8 | 0.863 [0.797, 0.929] | holds |
| SimpleCrossingS9N3 | frozen | 0.286 ± 0.296 | 0.278 ± 0.321 | 50.8 | 0.667 [0.517, 0.817] | holds |
| SimpleCrossingS9N3 | normal_ts1 | – | 0.945 ± 0.017 | 436.9 | – | – |
| SimpleCrossingS9N3 | normal_ts2 | – | 0.945 ± 0.018 | 436.8 | – | – |
| SimpleCrossingS9N3 | frozen_final | – | 0.949 ± 0.016 | 466.1 | -0.004 [-0.005, -0.003] | exploratory |
| BlockedUnlockPickup | normal | 0.936 ± 0.027 | 0.929 ± 0.040 | 214.9 | – | – |
| BlockedUnlockPickup | zero | 0.097 ± 0.124 | 0.140 ± 0.230 | 17.2 | 0.790 [0.681, 0.898] | holds |
| BlockedUnlockPickup | frozen | 0.241 ± 0.219 | 0.234 ± 0.258 | 21.8 | 0.695 [0.571, 0.820] | holds |
| BlockedUnlockPickup | normal_ts1 | – | 0.927 ± 0.048 | 217.4 | – | – |
| BlockedUnlockPickup | normal_ts2 | – | 0.933 ± 0.030 | 220.5 | – | – |
| BlockedUnlockPickup | frozen_final | – | 0.934 ± 0.034 | 226.7 | -0.005 [-0.015, 0.004] | exploratory |

Gate: {"MiniGrid-SimpleCrossingS9N3-v0": {"normal_aer": 0.9454028964168316, "all_streams_completed": true, "same_checkpoint": true, "passes": true}, "MiniGrid-BlockedUnlockPickup-v0": {"normal_aer": 0.9290593299304163, "all_streams_completed": true, "same_checkpoint": true, "passes": true}}

Verdict by the fixed rule: **verified (for our checkpoint)**
