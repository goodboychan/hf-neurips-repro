#!/usr/bin/env python3
"""Every Modal app run of this paper, from the committed logs: results/modal/attempts.{md,json}.

Usage (from the paper folder): python3 scripts/modal_attempts.py   (standard library only; no Modal call, no network)

Reads only committed files of this folder:
- logs/modal/console/<app>_console.log: the Modal client output of each `modal run`. The app id is the line after
  "View run at": the URL there held the Modal workspace name, which is the account name, so only the app id was
  kept (the home path became `<repo>` or `~`, and the client's "Logs may not be continuous" warnings were dropped).
- logs/modal/<sweep>_<UTC stamp>.log: the progress log each sweep writes (`_launch` in modal_app.py): requested
  hardware, one line per finished run, and the "finished in" line.
- results/modal/<sweep>_runs.jsonl: one line per run (status, exit code, GPU or CPU model).
- logs/modal/billing_report_2026-12-02.json, billing_report_2026-12-03.json and billing_report_2026-12-06.json: this app's rows of
  `modal billing report --start <date> -r h --show-resources --json`, written after the apps of that day had
  finished and their last hourly bucket had closed (2026-12-02 at about 17:04 UTC; 2026-12-03 after 06:00 UTC).
The launch times of apps 1-7 are the times of the `modal run` commands in the published agent traces
(chans/neurips26-repro-traces, 881662ec.jsonl and 9b21aab5.jsonl); the console logs themselves carry no time stamps.
Apps 8 (the open lead, 3 Dec) and 9 (the end-to-end test of the PASS/DIFF check, 6 Dec) take their launch time from
the stamp `_launch` writes into the progress log's name.
"""
import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
LOGS = PAPER / "logs" / "modal"
RES = PAPER / "results" / "modal"
BILLINGS = [LOGS / "billing_report_2026-12-02.json", LOGS / "billing_report_2026-12-03.json",
            LOGS / "billing_report_2026-12-06.json"]
TRACES = "https://huggingface.co/datasets/chans/neurips26-repro-traces/blob/main/"

# One entry per `modal run`, in the order they were started. Sweeps: progress log and runs file of each sweep the
# app ran. Extra functions: modal_app.py, besides one train_run container per run (`_launch`: "one container each").
APPS = [
    dict(console="probe_console.log", entry="probe", command="modal run modal_app.py::probe",
         launched="2026-12-02T01:01:50Z", trace="881662ec.jsonl",
         sweeps=["probe_t4_2026-12-02T010408Z", "probe_cpu_2026-12-02T010408Z", "probe_cpu2_2026-12-02T010408Z"],
         extra=["init_sweep x3 (0.25 CPU, 512 MiB)"], note="the image was built first"),
    dict(console="table4_console.log", entry="table4, run A", command="modal run modal_app.py::table4",
         launched="2026-12-02T01:19:14Z", trace="881662ec.jsonl", sweeps=["table4_t4_2026-12-02T011923Z"],
         extra=["init_sweep (0.25 CPU, 512 MiB)"]),
    dict(console="seeds_console.log", entry="seeds, run B", command="modal run modal_app.py::seeds",
         launched="2026-12-02T01:19:16Z", trace="881662ec.jsonl", sweeps=["seeds_cpu2_2026-12-02T011923Z"],
         extra=["init_sweep (0.25 CPU, 512 MiB)"]),
    dict(console="aggregate_console.log", entry="aggregate", command="modal run modal_app.py::aggregate",
         launched="2026-12-02T01:35:59Z", trace="881662ec.jsonl", sweeps=[],
         extra=["aggregate_remote (2 CPU, 4 GiB)"]),
    dict(console="quick_console.log", entry="quick", command="bash falsify.sh",
         launched="2026-12-02T01:39:11Z", trace="881662ec.jsonl", sweeps=["quick_cpu2_2026-12-02T013918Z"],
         extra=["init_sweep (0.25 CPU, 512 MiB)", "quick_report (1 CPU, 2 GiB)"]),
    dict(console="aggregate2_console.log", entry="aggregate (second)", command="modal run modal_app.py::aggregate",
         launched="2026-12-02T01:48:48Z", trace="881662ec.jsonl", sweeps=[],
         extra=["aggregate_remote (2 CPU, 4 GiB)"]),
    dict(console="quick_m170_console.log", entry="quick, client 1.7.0",
         command='uv run --with "modal==1.7.0" bash falsify.sh --sweep quick_cpu2_modal170',
         launched="2026-12-02T16:29:05Z", trace="9b21aab5.jsonl", sweeps=["quick_cpu2_modal170_2026-12-02T162910Z"],
         extra=["init_sweep (0.25 CPU, 512 MiB)", "quick_report (1 CPU, 2 GiB)"]),
    dict(console="lead_plr3e-3_console.log", entry="lead_policy_lr, open lead",
         command="modal run modal_app.py::lead_policy_lr",
         launched="2026-12-03T04:49:24Z", trace=None, sweeps=["seeds_cpu2_plr3e-3_2026-12-03T044924Z"],
         extra=["init_sweep (0.25 CPU, 512 MiB)"],
         note="Modal preempted two containers (seed 37, SG lr 3e-4 and 3e-5) and restarted them with the same input; "
              "both runs finished ok"),
    dict(console="quick_check1206_console.log", entry="quick, client 1.7.0, PASS/DIFF check",
         command='uv run --no-project --with "modal==1.7.0" bash falsify.sh --sweep quick_cpu2_check1206',
         launched="2026-12-06T09:39:15Z", trace=None, sweeps=["quick_cpu2_check1206_2026-12-06T093915Z"],
         extra=["init_sweep (0.25 CPU, 512 MiB)", "quick_report (1 CPU, 2 GiB)"]),
]
# README, Cost: "$5.34" for the follow-up (probe to final aggregate) and "$0.22" for the client 1.7.0 rerun.
README_COST = {"followup": 5.34, "rerun_m170": 0.22, "check_1206": 0.20}


def app_id(text):
    ids = sorted(set(re.findall(r"^(ap-[A-Za-z0-9]+)\s*$", text, flags=re.M)))
    assert len(ids) == 1, ids
    return ids[0]


def hw_text(cfg):
    parts = [cfg["gpu"]] if cfg.get("gpu") else []
    parts.append(f"{cfg['cpu']:g} CPU, {cfg['threads']} thread{'s' if cfg['threads'] > 1 else ''}")
    parts.append(f"{cfg['memory'] / 1024:g} GiB")
    return ", ".join(parts)


def sweep_info(stamp_name):
    text = (LOGS / f"{stamp_name}.log").read_text()
    head = re.match(r"\[(\S+)\] \w+: sweep=(\S+) hw=(\S+) (\{.*?\}) runs=(\d+)", text)
    fin = re.search(r"^\[(\S+)\] \w+ finished in (\d+)s: (\{.*?\}); missing=(\d+) raised=(\d+)", text, flags=re.M)
    sweep, cfg = head.group(2), json.loads(head.group(4))
    runs = [json.loads(l) for l in (RES / f"{sweep}_runs.jsonl").read_text().splitlines() if l.strip()]
    status = {}
    for r in runs:
        status[r["status"]] = status.get(r["status"], 0) + 1
    hosts = sorted({(r.get("gpu") or r.get("cpu_model") or "").split(",")[0] for r in runs})
    return {"sweep": sweep, "progress_log": f"logs/modal/{stamp_name}.log",
            "runs_file": f"results/modal/{sweep}_runs.jsonl", "hardware_key": head.group(3),
            "requested": hw_text(cfg), "runs": int(head.group(5)), "first_line_utc": head.group(1),
            "finished_utc": fin.group(1) if fin else None, "finished_in_s": int(fin.group(2)) if fin else None,
            "missing": int(fin.group(4)) if fin else None, "raised": int(fin.group(5)) if fin else None,
            "status": status, "nonzero_exit": sum(1 for r in runs if r.get("returncode") not in (0, None)),
            "reported_hardware": hosts}


def main():
    billing = [r for f in BILLINGS for r in json.loads(f.read_text())]
    billed = {}
    for r in billing:
        billed[r["object_id"]] = billed.get(r["object_id"], 0.0) + float(r["cost"])

    out = []
    for i, a in enumerate(APPS, 1):
        text = (LOGS / "console" / a["console"]).read_text()
        aid = app_id(text)
        sweeps = [sweep_info(s) for s in a["sweeps"]]
        exit_line = re.findall(r"^exit (-?\d+)$", text, flags=re.M)
        completed = "App completed" in text
        ok = completed and all(s["missing"] == 0 and s["raised"] == 0 and s["nonzero_exit"] == 0
                               and set(s["status"]) == {"ok"} for s in sweeps)
        if a["entry"].startswith("aggregate"):
            wrote = re.search(r"^wrote (\d+) files under results/modal/", text, flags=re.M)
            ok = ok and bool(wrote)
        runs = sum(s["runs"] for s in sweeps)
        outcome = "completed" if ok else "check the console log"
        if sweeps:
            outcome += ": " + ", ".join(f"{s['sweep']} {s['status']}" for s in sweeps).replace("'", "")
        elif a["entry"].startswith("aggregate"):
            outcome += f": wrote {wrote.group(1)} files to results/modal/"
        if exit_line:
            outcome += f"; exit {exit_line[-1]}"
        out.append({"n": i, "app_id": aid, "entry_point": a["entry"], "command": a["command"],
                    "launched_utc": a["launched"],
                    "launch_time_source": TRACES + a["trace"] if a["trace"] else f"logs/modal/{a['sweeps'][0]}.log (name)",
                    "runs": runs, "containers": f"{runs} train_run (one per run)" if runs else "",
                    "other_functions": a["extra"], "outcome": outcome, "note": a.get("note", ""),
                    "console_log": f"logs/modal/console/{a['console']}", "sweeps": sweeps,
                    "billed_usd": round(billed.get(aid, float("nan")), 4),
                    "billed_source": f"logs/modal/billing_report_{a['launched'][:10]}.json"})

    ids = [r["app_id"] for r in out]
    assert len(set(ids)) == len(ids), "an app id appears twice"
    assert set(billed) == set(ids), f"billing rows and apps differ: {sorted(set(billed) ^ set(ids))}"
    total = round(sum(billed.values()), 4)
    followup = round(sum(r["billed_usd"] for r in out[:6]), 2)
    rerun = round(out[6]["billed_usd"], 2)
    lead = round(out[7]["billed_usd"], 2)
    check = round(out[8]["billed_usd"], 2)
    assert (followup, rerun, check) == (README_COST["followup"], README_COST["rerun_m170"], README_COST["check_1206"]), \
        (followup, rerun, check)

    RES.mkdir(parents=True, exist_ok=True)
    doc = {"paper": "2605.27946", "modal_app": "sgprop-2605-27946", "written_by": "scripts/modal_attempts.py",
           "runs": out, "billed_usd": {"followup_probe_to_final_aggregate": followup, "client_1_7_0_rerun": rerun,
                                       "open_lead_policy_lr_3e-3": lead, "pass_fail_check_test": check,
                                       "total": round(total, 2)},
           "notes": ["Every app finished. No run inside an app failed (status ok for all runs, missing=0, raised=0); "
                     "in app 8 Modal restarted two preempted containers with the same input. The billing exports list "
                     "exactly these nine apps for the app name, and the agent traces contain no other `modal run` for "
                     "this paper."]}
    (RES / "attempts.json").write_text(json.dumps(doc, indent=2) + "\n")

    def hw(r):
        if not r["sweeps"]:
            return "CPU only: " + "; ".join(r["other_functions"])
        return "; ".join(f"{s['sweep']}: {s['requested']}" for s in r["sweeps"])

    lines = ["# Modal app runs for 2605.27946", "",
             "Written by [`scripts/modal_attempts.py`](../../scripts/modal_attempts.py) from the committed logs; "
             "machine-readable copy in [`attempts.json`](attempts.json). Apps 1–7 on 2026-12-02, app 8 on 2026-12-03, app 9 on 2026-12-06 (UTC).", "",
             "| # | Launched (UTC) | App id | Entry point | Command | Hardware requested per run | "
             "Runs (one container each) | Outcome | Billed |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        sw = r["sweeps"]
        span = (f" (runs logged {sw[0]['first_line_utc'][11:16]}–{max(s['finished_utc'] for s in sw)[11:16]})"
                if sw else "")
        note = f"; {r['note']}" if r["note"] else ""
        lines.append(f"| {r['n']} | {r['launched_utc'][11:19]}{span} | `{r['app_id']}` | {r['entry_point']} | "
                     f"`{r['command']}` | {hw(r)} | {r['runs'] or '–'} | {r['outcome']}{note} | ${r['billed_usd']:.4f} |")
    links = [f"[`logs/modal/{f.name}`](../../logs/modal/{f.name})" for f in BILLINGS]
    bills = ", ".join(links[:-1]) + " and " + links[-1]
    lines += ["", f"**Total billed: ${total:.2f}** (sum of {bills}): "
              f"${followup:.2f} for the follow-up (apps 1–6), ${rerun:.2f} for the client 1.7.0 rerun (app 7) and "
              f"${lead:.2f} for the open lead (app 8) and ${check:.2f} for the end-to-end test of the PASS/DIFF check "
              f"(app 9), as in the README. Budget: $20.", "",
              "Notes:", "",
              "- Every app finished, and every run inside it has status ok, exit code 0, and none missing or raised. "
              "In app 8 Modal preempted two containers and restarted them with the same input; both runs finished ok "
              "(the preempted containers had not written to the Volume). The billing exports list exactly these nine "
              "apps for the app name `sgprop-2605-27946`, and the agent traces contain no other `modal run` for this "
              "paper: there is no failed or stopped app run to list.",
              "- Launch times: the `modal run` commands in the published agent traces "
              f"([881662ec.jsonl]({TRACES}881662ec.jsonl) for apps 1–6, [9b21aab5.jsonl]({TRACES}9b21aab5.jsonl) for "
              "app 7); apps 8 and 9: the stamp in the progress log's name (the trace of the session that ran app 9 "
              "is not published). The bracketed times come from the sweeps' own "
              "progress logs.",
              "- Besides one `train_run` container per run, each sweep calls `init_sweep` once (0.25 CPU, 512 MiB), "
              "`quick` calls `quick_report` once (1 CPU, 2 GiB) and `aggregate` calls `aggregate_remote` once "
              "(2 CPU, 4 GiB); see `modal_app.py`.",
              "- The probe ran with the memory requests of that time (1.5 GiB CPU, 3 GiB T4); they were raised to "
              "4 GiB and 4.5 GiB before runs A and B (README, *Modal probe*).",
              "- Console logs: `logs/modal/console/`. The \"View run at\" URL was cut to the app id, because the URL "
              "contains the Modal workspace name (the account name).", ""]
    (RES / "attempts.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
