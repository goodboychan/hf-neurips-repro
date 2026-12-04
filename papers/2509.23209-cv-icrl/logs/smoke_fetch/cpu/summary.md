| Task | Arm | Paper AER | Ours AER (mean ± pop. SD) | Episodes/stream | Paired drop vs normal [95% CI] | Rule |
|---|---|---|---|---|---|---|
| SimpleCrossingS9N3 | normal | 0.942 ± 0.020 | 0.782 ± 0.088 | 1.0 | – | – |
| SimpleCrossingS9N3 | zero | 0.090 ± 0.152 | 0.562 ± 0.037 | 0.1 | nan [nan, nan] | unclear |
| SimpleCrossingS9N3 | frozen | 0.286 ± 0.296 | 0.714 ± 0.119 | 0.6 | nan [nan, nan] | unclear |
| SimpleCrossingS9N3 | normal_ts1 | – | 0.710 ± 0.111 | 0.8 | – | – |
| SimpleCrossingS9N3 | normal_ts2 | – | 0.723 ± 0.103 | 0.6 | – | – |
| SimpleCrossingS9N3 | frozen_final | – | 0.767 ± 0.135 | 1.4 | nan [nan, nan] | exploratory |
| BlockedUnlockPickup | normal | 0.936 ± 0.027 | 0.822 ± 0.071 | 1.8 | – | – |
| BlockedUnlockPickup | zero | 0.097 ± 0.124 | nan ± nan | 0.0 | nan [nan, nan] | unclear |
| BlockedUnlockPickup | frozen | 0.241 ± 0.219 | 0.763 ± 0.067 | 0.5 | nan [nan, nan] | unclear |
| BlockedUnlockPickup | normal_ts1 | – | 0.822 ± 0.069 | 1.6 | – | – |
| BlockedUnlockPickup | normal_ts2 | – | 0.805 ± 0.075 | 1.5 | – | – |
| BlockedUnlockPickup | frozen_final | – | 0.902 ± 0.034 | 3.0 | nan [nan, nan] | exploratory |

Gate: {"MiniGrid-SimpleCrossingS9N3-v0": {"normal_aer": 0.7816840298473835, "all_streams_completed": false, "same_checkpoint": true, "passes": false}, "MiniGrid-BlockedUnlockPickup-v0": {"normal_aer": 0.8221628310387595, "all_streams_completed": false, "same_checkpoint": true, "passes": false}}

Verdict by the fixed rule: **inconclusive (gate failed: normal arm not comparable to the paper)**
