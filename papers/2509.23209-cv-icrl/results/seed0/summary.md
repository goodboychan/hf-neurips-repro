| Task | Arm | Paper AER | Ours AER (mean ± pop. SD) | Episodes/stream | Paired drop vs normal [95% CI] | Rule |
|---|---|---|---|---|---|---|
| SimpleCrossingS9N3 | normal | 0.942 ± 0.020 | 0.942 ± 0.019 | 410.9 | – | – |
| SimpleCrossingS9N3 | zero | 0.090 ± 0.152 | 0.079 ± 0.138 | 26.6 | 0.863 [0.800, 0.926] | holds |
| SimpleCrossingS9N3 | frozen | 0.286 ± 0.296 | 0.293 ± 0.289 | 44.0 | 0.649 [0.515, 0.783] | holds |
| SimpleCrossingS9N3 | normal_ts1 | – | 0.942 ± 0.020 | 413.3 | – | – |
| SimpleCrossingS9N3 | normal_ts2 | – | 0.941 ± 0.020 | 412.9 | – | – |
| SimpleCrossingS9N3 | frozen_final | – | 0.950 ± 0.016 | 478.1 | -0.009 [-0.011, -0.007] | exploratory |
| BlockedUnlockPickup | normal | 0.936 ± 0.027 | 0.945 ± 0.015 | 241.8 | – | – |
| BlockedUnlockPickup | zero | 0.097 ± 0.124 | 0.054 ± 0.094 | 14.1 | 0.891 [0.844, 0.937] | holds |
| BlockedUnlockPickup | frozen | 0.241 ± 0.219 | 0.264 ± 0.239 | 22.2 | 0.681 [0.565, 0.798] | holds |
| BlockedUnlockPickup | normal_ts1 | – | 0.944 ± 0.013 | 236.3 | – | – |
| BlockedUnlockPickup | normal_ts2 | – | 0.946 ± 0.012 | 240.4 | – | – |
| BlockedUnlockPickup | frozen_final | – | 0.943 ± 0.017 | 236.4 | 0.002 [-0.001, 0.006] | exploratory |

Gate: {"MiniGrid-SimpleCrossingS9N3-v0": {"normal_aer": 0.9415000675482906, "all_streams_completed": true, "same_checkpoint": true, "passes": true}, "MiniGrid-BlockedUnlockPickup-v0": {"normal_aer": 0.9449637152093617, "all_streams_completed": true, "same_checkpoint": true, "passes": true}}

Verdict by the fixed rule: **verified (for our checkpoint)**
