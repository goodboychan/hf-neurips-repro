# Modal app runs for 2605.25267

Written by [`scripts/modal_attempts.py`](../../scripts/modal_attempts.py) from the committed logs; machine-readable copy in [`attempts.json`](attempts.json). Times are UTC: first process start to last process end inside the containers.

| # | Date (UTC) | App id | Run | Command | Hardware (requested) | Containers | Outcome | Billed |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-30 22:49–22:50 | `ap-JGhBDGfB6OSNEBwkWcA1Ra` | M1 probe, H100, first attempt | `modal run modal_app.py::m1 --gpu H100` | H100, 8 CPU, 32 GiB | 2 | failed: SCARED finished, then the local client could not unpickle its result (a TorchVersion object; no torch locally), the app stopped and the Q-B container was cancelled during its updates (README, Modal probe M1) | $0.27 (README) |
| 2 | 2026-11-30 22:52–22:54 | `ap-HEmdYGp51v1LHdsUrEGzVS` | M1 probe, H100 | `modal run modal_app.py::m1 --gpu H100` | H100, 8 CPU, 32 GiB | 2 | completed, every process exit 0 | $0.38 (README) |
| 3 | 2026-11-30 22:58–23:02 | `ap-d3dK0jlLHx4KgMIjHz7Cki` | M1 probe, L40S | `modal run modal_app.py::m1 --gpu L40S` | L40S, 8 CPU, 32 GiB | 2 | completed, every process exit 0 | $0.36 (README) |
| 4 | 2026-12-01 01:23–01:27 | `ap-PRrbZhIyj3iEvQlgqqB4Hq` | M2 probe, both methods in one container | `modal run modal_app.py::m2 --batches 400` | H100, 6 CPU, 24 GiB | 1 | completed, every process exit 0 | about $0.30 (README) |
| 5 | 2026-12-01 01:31–16:05 | `ap-tsb5jCMYqGVN3U7hVdc7Ng` | training, seed 42, 130 epochs, both methods in one container | `modal run --detach modal_app.py::train_entry --epochs 130 --seed 42` | H100, 6 CPU, 24 GiB | 1 | completed, every process exit 0 | about $64.62 (README) |
| 6 | 2026-12-02 00:56–00:58 | `ap-X7e0UsVRdjli7DVVvJ4Exv` | smoke test of quick, released checkpoint, 3,000 steps | `modal run modal_app.py::quick --steps 3000` | T4, 2 CPU, 8 GiB | 1 | completed, every process exit 0 | $0.031 (billing export) |
| 7 | 2026-12-02 00:59–01:01 | `ap-lIezf1CZQN6VRCv889jC8G` | smoke test of a Volume checkpoint (SCARED, epoch 130), 3,000 steps | `modal run modal_app.py::evaluate_entry --specs train_scared_seed42/ckpts/policy_weights/policy_epoch_130.pt --steps 3000` | T4, 2 CPU, 8 GiB | 1 | completed, every process exit 0 | $0.031 (billing export) |
| 8 | 2026-12-02 01:02–02:40 | `ap-E3QkIBGJg1B0myNRV9pWoS` | full quick, released checkpoint, 150,000 steps | `modal run --detach modal_app.py::quick` | T4, 2 CPU, 8 GiB | 1 | completed, every process exit 0 | $1.25 (billing export) |
| 9 | 2026-12-02 02:59–03:01 | `ap-OZgnKkB9DWndck77YsBhgO` | smoke test of quick on the Python 3.11 image, client 1.7.0 (image rebuilt first) | `uvx --from "modal==1.7.0" modal run modal_app.py::quick --steps 3000` (client 1.7.0) | T4, 2 CPU, 8 GiB | 1 | completed, every process exit 0 | $0.033 (billing export) |

**Total billed: $67.27**: $65.93 for 2026-11-30 and 2026-12-01 (`modal billing report` with all hours closed, as given in the README) and $1.34 for 2026-12-02 (sum of [`logs/modal_billing_report_2026-12-02.json`](../../logs/modal_billing_report_2026-12-02.json)). The agreed budget was $80.

Notes:

- Logs: the driver log of each run (`driver_log` in the JSON) is the Modal client output; the per-process logs hold the `### start` and `### exit` lines read here. In the driver logs, the "View run at" URL was cut to the app id, because the URL contains the Modal workspace name (the account name).
- Billed cost per run: the billing export gives every run of 2026-12-02 by app id. For 2026-11-30 and 2026-12-01 only the README figures exist (M1 runs, M2 about $0.30); the training row is the rest of the $65.93.
- The README dates the M1 probes 2026-12-01, the local calendar date; in UTC they ran on 2026-11-30.
- Not app runs: a first attempt to start both smoke tests from one background shell started only the quick one; the other never reached Modal (no app, no cost). It was rerun as run 7.
