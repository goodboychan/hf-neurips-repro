# Modal app runs for 2605.27946

Written by [`scripts/modal_attempts.py`](../../scripts/modal_attempts.py) from the committed logs; machine-readable copy in [`attempts.json`](attempts.json). Apps 1–7 on 2026-12-02, app 8 on 2026-12-03, app 9 on 2026-12-06 (UTC).

| # | Launched (UTC) | App id | Entry point | Command | Hardware requested per run | Runs (one container each) | Outcome | Billed |
|---|---|---|---|---|---|---|---|---|
| 1 | 01:01:50 (runs logged 01:04–01:44) | `ap-kiGt8vDFb3ahk6r9UGgXbc` | probe | `modal run modal_app.py::probe` | probe_t4: T4, 1 CPU, 1 thread, 3 GiB; probe_cpu: 0.5 CPU, 1 thread, 1.5 GiB; probe_cpu2: 1 CPU, 2 threads, 1.5 GiB | 10 | completed: probe_t4 {ok: 4}, probe_cpu {ok: 4}, probe_cpu2 {ok: 2}; exit 0; the image was built first | $0.2343 |
| 2 | 01:19:14 (runs logged 01:19–01:35) | `ap-JHnakP1u7rdYpLCsJfBaHw` | table4, run A | `modal run modal_app.py::table4` | table4_t4: T4, 1 CPU, 1 thread, 4.5 GiB | 48 | completed: table4_t4 {ok: 48}; exit 0 | $1.4039 |
| 3 | 01:19:16 (runs logged 01:19–01:29) | `ap-ZvabcYXyRvxKScCjbzrOUv` | seeds, run B | `modal run modal_app.py::seeds` | seeds_cpu2: 1 CPU, 2 threads, 4 GiB | 240 | completed: seeds_cpu2 {ok: 240}; exit 0 | $3.4771 |
| 4 | 01:35:59 | `ap-ifFQKlgmrki6sxzru6hWlx` | aggregate | `modal run modal_app.py::aggregate` | CPU only: aggregate_remote (2 CPU, 4 GiB) | – | completed: wrote 30 files to results/modal/ | $0.0044 |
| 5 | 01:39:11 (runs logged 01:39–01:47) | `ap-giEGrpgcUMuYI3Mui9c3qF` | quick | `bash falsify.sh` | quick_cpu2: 1 CPU, 2 threads, 4 GiB | 20 | completed: quick_cpu2 {ok: 20} | $0.2122 |
| 6 | 01:48:48 | `ap-lHQMKcNC2o1yru8zbE5c8D` | aggregate (second) | `modal run modal_app.py::aggregate` | CPU only: aggregate_remote (2 CPU, 4 GiB) | – | completed: wrote 31 files to results/modal/ | $0.0078 |
| 7 | 16:29:05 (runs logged 16:29–16:37) | `ap-rl5PAbCm9c3BfR9dfsQwpc` | quick, client 1.7.0 | `uv run --with "modal==1.7.0" bash falsify.sh --sweep quick_cpu2_modal170` | quick_cpu2_modal170: 1 CPU, 2 threads, 4 GiB | 20 | completed: quick_cpu2_modal170 {ok: 20}; exit 0 | $0.2199 |
| 8 | 04:49:24 (runs logged 04:49–05:01) | `ap-fEUHul11AG5vKL7AbdPRMP` | lead_policy_lr, open lead | `modal run modal_app.py::lead_policy_lr` | seeds_cpu2_plr3e-3: 1 CPU, 2 threads, 4 GiB | 200 | completed: seeds_cpu2_plr3e-3 {ok: 200}; exit 0; Modal preempted two containers (seed 37, SG lr 3e-4 and 3e-5) and restarted them with the same input; both runs finished ok | $3.3933 |
| 9 | 09:39:15 (runs logged 09:39–09:47) | `ap-e9byvFoQ8AJIVo2ecfsZ2m` | quick, client 1.7.0, PASS/DIFF check | `uv run --no-project --with "modal==1.7.0" bash falsify.sh --sweep quick_cpu2_check1206` | quick_cpu2_check1206: 1 CPU, 2 threads, 4 GiB | 20 | completed: quick_cpu2_check1206 {ok: 20}; exit 0 | $0.2018 |

**Total billed: $9.15** (sum of [`logs/modal/billing_report_2026-12-02.json`](../../logs/modal/billing_report_2026-12-02.json), [`logs/modal/billing_report_2026-12-03.json`](../../logs/modal/billing_report_2026-12-03.json) and [`logs/modal/billing_report_2026-12-06.json`](../../logs/modal/billing_report_2026-12-06.json)): $5.34 for the follow-up (apps 1–6), $0.22 for the client 1.7.0 rerun (app 7) and $3.39 for the open lead (app 8) and $0.20 for the end-to-end test of the PASS/DIFF check (app 9), as in the README. Budget: $20.

Notes:

- Every app finished, and every run inside it has status ok, exit code 0, and none missing or raised. In app 8 Modal preempted two containers and restarted them with the same input; both runs finished ok (the preempted containers had not written to the Volume). The billing exports list exactly these nine apps for the app name `sgprop-2605-27946`, and the agent traces contain no other `modal run` for this paper: there is no failed or stopped app run to list.
- Launch times: the `modal run` commands in the published agent traces ([881662ec.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/881662ec.jsonl) for apps 1–6, [9b21aab5.jsonl](https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/9b21aab5.jsonl) for app 7); apps 8 and 9: the stamp in the progress log's name (the trace of the session that ran app 9 is not published). The bracketed times come from the sweeps' own progress logs.
- Besides one `train_run` container per run, each sweep calls `init_sweep` once (0.25 CPU, 512 MiB), `quick` calls `quick_report` once (1 CPU, 2 GiB) and `aggregate` calls `aggregate_remote` once (2 CPU, 4 GiB); see `modal_app.py`.
- The probe ran with the memory requests of that time (1.5 GiB CPU, 3 GiB T4); they were raised to 4 GiB and 4.5 GiB before runs A and B (README, *Modal probe*).
- Console logs: `logs/modal/console/`. The "View run at" URL was cut to the app id, because the URL contains the Modal workspace name (the account name).
