| Task | Arm | Paper AER | Ours AER (mean ± pop. SD) | Episodes/stream | Paired drop vs normal [95% CI] | Rule |
|---|---|---|---|---|---|---|
| SimpleCrossingS9N3 | normal | 0.942 ± 0.020 | 0.752 ± 0.147 | 0.8 | – | – |
| SimpleCrossingS9N3 | zero | 0.090 ± 0.152 | 0.711 ± 0.019 | 0.1 | nan [nan, nan] | unclear |
| SimpleCrossingS9N3 | frozen | 0.286 ± 0.296 | 0.764 ± 0.115 | 0.5 | nan [nan, nan] | unclear |
| SimpleCrossingS9N3 | normal_ts1 | – | 0.725 ± 0.122 | 0.7 | – | – |
| SimpleCrossingS9N3 | normal_ts2 | – | 0.710 ± 0.125 | 0.8 | – | – |
| SimpleCrossingS9N3 | frozen_final | – | 0.761 ± 0.105 | 0.9 | nan [nan, nan] | exploratory |
| BlockedUnlockPickup | normal | 0.936 ± 0.027 | 0.800 ± 0.081 | 1.4 | – | – |
| BlockedUnlockPickup | zero | 0.097 ± 0.124 | nan ± nan | 0.0 | nan [nan, nan] | unclear |
| BlockedUnlockPickup | frozen | 0.241 ± 0.219 | 0.785 ± 0.061 | 0.4 | nan [nan, nan] | unclear |
| BlockedUnlockPickup | normal_ts1 | – | 0.818 ± 0.079 | 1.4 | – | – |
| BlockedUnlockPickup | normal_ts2 | – | 0.822 ± 0.077 | 1.8 | – | – |
| BlockedUnlockPickup | frozen_final | – | 0.887 ± 0.047 | 2.5 | nan [nan, nan] | exploratory |

Gate: {"MiniGrid-SimpleCrossingS9N3-v0": {"normal_aer": 0.7521990711490313, "all_streams_completed": false, "same_checkpoint": true, "passes": false}, "MiniGrid-BlockedUnlockPickup-v0": {"normal_aer": 0.7997395809118947, "all_streams_completed": false, "same_checkpoint": true, "passes": false}}

Verdict by the fixed rule: **inconclusive (gate failed: normal arm not comparable to the paper)**
