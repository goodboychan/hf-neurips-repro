# x86 check: our published checkpoints on x86 against the reported results

Plan fixed in the README before the x86 run. Tolerance for v_0: 1e-05; normal-arm yardstick 0.0045; other arms 2 x SE over the 20 streams.

## Exact

| Task | Arm | Checkpoint SHA-256 | Write-back rule exact |
|---|---|---|---|
| SimpleCrossingS9N3 | normal | match | yes |
| SimpleCrossingS9N3 | zero | match | yes |
| SimpleCrossingS9N3 | frozen | match | yes |
| SimpleCrossingS9N3 | normal_ts1 | match | yes |
| SimpleCrossingS9N3 | normal_ts2 | match | yes |
| SimpleCrossingS9N3 | frozen_final | match | yes |
| BlockedUnlockPickup | normal | match | yes |
| BlockedUnlockPickup | zero | match | yes |
| BlockedUnlockPickup | frozen | match | yes |
| BlockedUnlockPickup | normal_ts1 | match | yes |
| BlockedUnlockPickup | normal_ts2 | match | yes |
| BlockedUnlockPickup | frozen_final | match | yes |

All exact: **yes**

## Close: first raw prediction v_0

| Task | Max abs diff (20 streams) | Mean abs diff | Bit-identical | Within tolerance | x86 v_0 same in all arms |
|---|---|---|---|---|---|
| SimpleCrossingS9N3 | 3.28e-07 | 9.69e-08 | no | yes | yes |
| BlockedUnlockPickup | 1.79e-07 | 8.34e-08 | no | yes | yes |

## Same conclusion

| Task | Gate (x86) | Cell | Ours | x86 | x86 mean drop [95% CI] |
|---|---|---|---|---|---|
| SimpleCrossingS9N3 | passes | zero | holds | holds | 0.863 [0.800, 0.926] |
| SimpleCrossingS9N3 | passes | frozen | holds | holds | 0.649 [0.515, 0.783] |
| BlockedUnlockPickup | passes | zero | holds | holds | 0.891 [0.844, 0.937] |
| BlockedUnlockPickup | passes | frozen | holds | holds | 0.681 [0.565, 0.798] |

Verdict by the rule: ours *verified (for our checkpoint)*, x86 *verified (for our checkpoint)*; same conclusion: **yes**

## Within noise: AER

| Task | Arm | Ours | x86 | x86 − ours | Yardstick | Within | Paired diff 95% CI | Raw trace bit-identical | First step raw differs (> tol) | Streams with identical returns |
|---|---|---|---|---|---|---|---|---|---|---|
| SimpleCrossingS9N3 | normal | 0.9415 | 0.9415 | +0.0000 | 0.0045 (3 x torch-seed range) | yes | [+0.0000, +0.0000] | no | 0 (91) | 20 of 20 |
| SimpleCrossingS9N3 | zero | 0.0786 | 0.0786 | +0.0000 | 0.0633 (2 x SE over 20 streams) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| SimpleCrossingS9N3 | frozen | 0.2927 | 0.2927 | +0.0000 | 0.1325 (2 x SE over 20 streams) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| SimpleCrossingS9N3 | normal_ts1 | 0.9416 | 0.9416 | +0.0000 | 0.0045 (3 x torch-seed range) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| SimpleCrossingS9N3 | normal_ts2 | 0.9415 | 0.9415 | +0.0000 | 0.0045 (3 x torch-seed range) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| SimpleCrossingS9N3 | frozen_final | 0.9502 | 0.9502 | +0.0000 | 0.0074 (2 x SE over 20 streams) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| BlockedUnlockPickup | normal | 0.9450 | 0.9450 | +0.0000 | 0.0045 (3 x torch-seed range) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| BlockedUnlockPickup | zero | 0.0544 | 0.0544 | +0.0000 | 0.0432 (2 x SE over 20 streams) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| BlockedUnlockPickup | frozen | 0.2637 | 0.2637 | +0.0000 | 0.1097 (2 x SE over 20 streams) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| BlockedUnlockPickup | normal_ts1 | 0.9441 | 0.9441 | +0.0000 | 0.0045 (3 x torch-seed range) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| BlockedUnlockPickup | normal_ts2 | 0.9456 | 0.9456 | +0.0000 | 0.0045 (3 x torch-seed range) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |
| BlockedUnlockPickup | frozen_final | 0.9426 | 0.9426 | +0.0000 | 0.0079 (2 x SE over 20 streams) | yes | [+0.0000, +0.0000] | no | 0 (–) | 20 of 20 |

All within noise: **yes**
