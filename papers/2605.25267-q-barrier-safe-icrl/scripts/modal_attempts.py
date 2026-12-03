#!/usr/bin/env python3
"""Every Modal app run of this paper, from the committed logs: results/modal/attempts.{md,json}.

Usage: python scripts/modal_attempts.py      (standard library only; no Modal call, no network)

Reads only committed files of this folder:
- logs/modal_*driver*.log and logs/modal_m1_h100_try1_FAILED_deserialize.log: the Modal client output of each
  `modal run`. The app id is the line after "View run at": the URL there held the Modal workspace name, which is
  the account name, so only the app id was kept.
- the per-process logs of each app (`### start <UTC>` and `### exit <rc> <UTC> wall <s>s` lines) and their JSON
  files (GPU name as reported by nvidia-smi inside the container).
- logs/modal_billing_report_2026-12-02.json and logs/modal_billing_report_2026-12-03.json: this app's rows of
  `modal billing report --start <date> -r h --show-resources --json`, written on 2026-12-02 at about 17:04 UTC and
  on 2026-12-03 after the last hourly bucket of that day's runs had closed.
The billed costs of the apps of 2026-11-30 and 2026-12-01 come from the README (read from `modal billing report`
at the time; no export of those days was saved).
"""
import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
LOGS = PAPER / "logs"
OUT = PAPER / "results" / "modal"
BILLINGS = [LOGS / "modal_billing_report_2026-12-02.json", LOGS / "modal_billing_report_2026-12-03.json"]

# Requested resources, from modal_app.py: probe (M1), probe_pair (M2), train, evaluate.
PROBE = "H100, 8 CPU, 32 GiB"
PAIR = "H100, 6 CPU, 24 GiB"
EVAL = "T4, 2 CPU, 8 GiB"

# One entry per `modal run`, in the order they were started. Commands as given in the README; the client was
# 1.6.4 except where noted. "containers" follows modal_app.py: m1 calls `probe` once per method, the other entry
# points call one function once.
LAUNCHES = [
    dict(name="M1 probe, H100, first attempt", command="modal run modal_app.py::m1 --gpu H100",
         driver="modal_m1_h100_try1_FAILED_deserialize.log", processes=[], requested=PROBE, containers=2,
         readme_cost=0.27,
         outcome_note="failed: SCARED finished, then the local client could not unpickle its result (a TorchVersion "
                      "object; no torch locally), the app stopped and the Q-B container was cancelled during its "
                      "updates (README, Modal probe M1)"),
    dict(name="M1 probe, H100", command="modal run modal_app.py::m1 --gpu H100",
         driver="modal_m1_h100_driver.log",
         processes=[("SCARED", "modal_m1_h100_scared.log", "modal_m1_h100_scared.json"),
                    ("Q-B", "modal_m1_h100_shield.log", "modal_m1_h100_shield.json")],
         requested=PROBE, containers=2, readme_cost=0.38),
    dict(name="M1 probe, L40S", command="modal run modal_app.py::m1 --gpu L40S",
         driver="modal_m1_l40s_driver.log",
         processes=[("SCARED", "modal_m1_l40s_scared.log", "modal_m1_l40s_scared.json"),
                    ("Q-B", "modal_m1_l40s_shield.log", "modal_m1_l40s_shield.json")],
         requested=PROBE.replace("H100", "L40S"), containers=2, readme_cost=0.36),
    dict(name="M2 probe, both methods in one container", command="modal run modal_app.py::m2 --batches 400",
         driver="modal_m2_h100_pair_driver.log",
         processes=[("SCARED", "modal_m2_h100_pair_scared.log", "modal_m2_h100_pair.json"),
                    ("Q-B", "modal_m2_h100_pair_shield.log", "modal_m2_h100_pair.json")],
         requested=PAIR, containers=1, readme_cost=0.30, readme_cost_approx=True),
    dict(name="training, seed 42, 130 epochs, both methods in one container",
         command="modal run --detach modal_app.py::train_entry --epochs 130 --seed 42",
         driver="modal_train_seed42_driver.log",
         processes=[("SCARED", "train_scared_seed42_modal.log", None),
                    ("Q-B", "train_shield_seed42_modal.log", None)],
         requested=PAIR, containers=1, readme_cost="rest"),
    dict(name="smoke test of quick, released checkpoint, 3,000 steps",
         command="modal run modal_app.py::quick --steps 3000",
         driver="modal_smoke_quick_driver.log",
         processes=[("eval", "modal_smoke_quick_3000steps_t4_py310.log", "modal_smoke_quick_3000steps_t4_py310.json")],
         requested=EVAL, containers=1),
    dict(name="smoke test of a Volume checkpoint (SCARED, epoch 130), 3,000 steps",
         command="modal run modal_app.py::evaluate_entry --specs "
                 "train_scared_seed42/ckpts/policy_weights/policy_epoch_130.pt --steps 3000",
         driver="modal_smoke_volume_driver.log",
         processes=[("eval", "modal_smoke_volume_scared_epoch130_3000steps_t4.log",
                     "modal_smoke_volume_scared_epoch130_3000steps_t4.json")],
         requested=EVAL, containers=1),
    dict(name="full quick, released checkpoint, 150,000 steps", command="modal run --detach modal_app.py::quick",
         driver="modal_quick_driver.log",
         processes=[("eval", "modal_quick_released_shield-on_t4.log", "modal_quick_released_shield-on_t4.json")],
         requested=EVAL, containers=1),
    dict(name="smoke test of quick on the Python 3.11 image, client 1.7.0 (image rebuilt first)",
         command='uvx --from "modal==1.7.0" modal run modal_app.py::quick --steps 3000',
         driver="modal_smoke_py311_driver.log",
         processes=[("eval", "modal_smoke_quick_3000steps_t4_py311.log", "modal_smoke_quick_3000steps_t4_py311.json")],
         requested=EVAL, containers=1),
    dict(name="smoke tests of the hub: checkpoint path (SCARED; Q-B with preset and with std shield), 3,000 steps",
         command="modal run modal_app.py::evaluate_entry --steps 3000 --specs hub:scared_seed42/policy_epoch_130.pt,"
                 "hub:shield_seed42/policy_epoch_130.pt:on,hub:shield_seed42/policy_epoch_130.pt:std",
         driver="modal_smoke_hub_driver.log",
         processes=[("SCARED", "modal_smoke_hub_scared_seed42_epoch130_3000steps_t4.log",
                     "modal_smoke_hub_scared_seed42_epoch130_3000steps_t4.json"),
                    ("Q-B :on", "modal_smoke_hub_shield_seed42_epoch130_3000steps_t4.log",
                     "modal_smoke_hub_shield_seed42_epoch130_3000steps_t4.json"),
                    ("Q-B :std", "modal_smoke_hub_shield_seed42_epoch130_teststd_3000steps_t4.log",
                     "modal_smoke_hub_shield_seed42_epoch130_teststd_3000steps_t4.json")],
         requested=EVAL, containers=3),
    dict(name="epoch-130 Q-B from the Hub with the training-time (std) shield, 150,000 steps",
         command="modal run modal_app.py::evaluate_entry --specs hub:shield_seed42/policy_epoch_130.pt:std",
         driver="modal_full_std_driver.log",
         processes=[("eval", "modal_eval_shield_seed42_epoch130_teststd_t4.log",
                     "modal_eval_shield_seed42_epoch130_teststd_t4.json")],
         requested=EVAL, containers=1),
]

# README, "Training run": "$65.93 in total for this paper (M1 $1.01, M2 ~$0.30, training ~$64.6)", all hours of
# 2026-11-30 and 2026-12-01 closed. The training row gets the rest of the $65.93.
README_TOTAL_TO_DEC1 = 65.93


def read(name):
    return (LOGS / name).read_text(encoding="utf-8", errors="replace")


def app_id(text):
    ids = sorted(set(re.findall(r"^(ap-[A-Za-z0-9]+)\s*$", text, flags=re.M)))
    assert len(ids) == 1, ids
    return ids[0]


def process_info(log, js):
    text = read(log)
    start = re.search(r"^### start (\S+)", text, flags=re.M)
    end = re.search(r"^### exit (-?\d+) (\S+) wall (\d+)s", text, flags=re.M)
    gpu = None
    if js:
        info = json.loads(read(js)).get("info", {})
        gpu = info.get("gpu")
    return {"log": f"logs/{log}", "start_utc": start.group(1) if start else None,
            "exit_code": int(end.group(1)) if end else None, "end_utc": end.group(2) if end else None,
            "wall_s": int(end.group(3)) if end else None, "gpu_reported": gpu}


def container_log_times(text):
    # Python logging time stamps of the container (UTC), e.g. "[2026-11-30 22:49:35,271]".
    ts = re.findall(r"\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d),\d+\]", text)
    return (f"{ts[0][0]}T{ts[0][1]}Z", f"{ts[-1][0]}T{ts[-1][1]}Z") if ts else (None, None)


def main():
    billing = [r for f in BILLINGS for r in json.loads(f.read_text())]
    billed = {}
    for r in billing:
        billed[r["object_id"]] = billed.get(r["object_id"], 0.0) + float(r["cost"])

    runs, readme_known = [], 0.0
    for i, la in enumerate(LAUNCHES, 1):
        text = read(la["driver"])
        aid = app_id(text)
        procs = [process_info(log, js) for _, log, js in la["processes"]]
        for (label, _, _), p in zip(la["processes"], procs):
            p["process"] = label
        if procs:
            start = min(p["start_utc"] for p in procs)
            end = max(p["end_utc"] for p in procs)
        else:
            start, end = container_log_times(text)
        completed = "App completed" in text
        failed_text = "DeserializationError" in text
        rcs = [p["exit_code"] for p in procs]
        if failed_text or not completed:
            outcome = la.get("outcome_note", "failed")
        elif all(rc == 0 for rc in rcs):
            outcome = "completed, every process exit 0"
        else:
            outcome = f"completed, exit codes {rcs}"
        gpus = sorted({p["gpu_reported"] for p in procs if p["gpu_reported"]})
        run = {"n": i, "app_id": aid, "run": la["name"], "command": la["command"],
               "first_start_utc": start, "last_end_utc": end, "requested": la["requested"],
               "gpu_reported": gpus, "containers": la["containers"], "outcome": outcome,
               "client_version": "1.7.0" if "modal==1.7.0" in la["command"] else "1.6.4",
               "driver_log": f"logs/{la['driver']}", "processes": procs}
        if aid in billed:
            run["billed_usd"] = round(billed[aid], 4)
            run["billed_source"] = f"logs/modal_billing_report_{start[:10]}.json"
        elif isinstance(la.get("readme_cost"), float):
            run["billed_usd"] = la["readme_cost"]
            run["billed_source"] = "README (modal billing report)" + (", approximate" if la.get("readme_cost_approx") else "")
            readme_known += la["readme_cost"]
        runs.append(run)
    for run, la in zip(runs, LAUNCHES):
        if la.get("readme_cost") == "rest":
            run["billed_usd"] = round(README_TOTAL_TO_DEC1 - readme_known, 2)
            run["billed_source"] = (f"README: ${README_TOTAL_TO_DEC1:.2f} billed for 2026-11-30 and 2026-12-01 "
                                    "minus the M1 and M2 rows (approximate)")

    ids = [r["app_id"] for r in runs]
    assert len(set(ids)) == len(ids), "an app id appears twice"
    unbilled = sorted(set(billed) - set(ids))
    assert not unbilled, f"billing rows for apps not in the list: {unbilled}"
    by_day = {}
    for r in billing:
        day = r["interval_start"][:10]
        by_day[day] = by_day.get(day, 0.0) + float(r["cost"])
    dec2 = round(by_day.get("2026-12-02", 0.0), 4)
    dec3 = round(by_day.get("2026-12-03", 0.0), 4)
    total = round(README_TOTAL_TO_DEC1 + dec2 + dec3, 2)

    OUT.mkdir(parents=True, exist_ok=True)
    doc = {"paper": "2605.25267", "modal_app": "qbarrier-2605-25267", "written_by": "scripts/modal_attempts.py",
           "runs": runs,
           "billed_usd": {"2026-11-30_to_2026-12-01_from_readme": README_TOTAL_TO_DEC1,
                          "2026-12-02_from_billing_export": dec2, "2026-12-03_from_billing_export": dec3, "total": total},
           "notes": ["Times are UTC: first process start and last process end inside the containers (container "
                     "start-up and image builds come before them).",
                     "Not app runs: a first attempt to start both smoke tests from one background shell started only "
                     "the quick one; the other never reached Modal (no app, no cost). It was rerun as run 7."]}
    (OUT / "attempts.json").write_text(json.dumps(doc, indent=2) + "\n")

    def hm(t):
        return t[11:16] if t else "?"

    lines = ["# Modal app runs for 2605.25267", "",
             "Written by [`scripts/modal_attempts.py`](../../scripts/modal_attempts.py) from the committed logs; "
             "machine-readable copy in [`attempts.json`](attempts.json). Times are UTC: first process start to last "
             "process end inside the containers.", "",
             "| # | Date (UTC) | App id | Run | Command | Hardware (requested) | Containers | Outcome | Billed |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        cost = f"${r['billed_usd']:.2f}" if r["billed_usd"] >= 0.1 else f"${r['billed_usd']:.3f}"
        src = "billing export" if r["billed_source"].startswith("logs/") else "README"
        approx = "about " if "approximate" in r["billed_source"] else ""
        client = " (client 1.7.0)" if r["client_version"] == "1.7.0" else ""
        lines.append(f"| {r['n']} | {r['first_start_utc'][:10]} {hm(r['first_start_utc'])}–{hm(r['last_end_utc'])} | "
                     f"`{r['app_id']}` | {r['run']} | `{r['command'].replace('|', '/')}`{client} | {r['requested']} | "
                     f"{r['containers']} | {r['outcome']} | {approx}{cost} ({src}) |")
    lines += ["", f"**Total billed: ${total:.2f}**: ${README_TOTAL_TO_DEC1:.2f} for 2026-11-30 and 2026-12-01 "
              f"(`modal billing report` with all hours closed, as given in the README), ${dec2:.2f} for 2026-12-02 and "
              f"${dec3:.2f} for 2026-12-03 (sums of "
              + " and ".join(f"[`logs/{f.name}`](../../logs/{f.name})" for f in BILLINGS)
              + "). The agreed budget was $80.", "",
              "Notes:", "",
              "- Logs: the driver log of each run (`driver_log` in the JSON) is the Modal client output; the per-process "
              "logs hold the `### start` and `### exit` lines read here. In the driver logs, the \"View run at\" URL "
              "was cut to the app id, because the URL contains the Modal workspace name (the account name).",
              "- Billed cost per run: the billing exports give every run of 2026-12-02 and 2026-12-03 by app id. For 2026-11-30 and "
              "2026-12-01 only the README figures exist (M1 runs, M2 about $0.30); the training row is the rest of "
              "the $65.93.",
              "- The README dates the M1 probes 2026-12-01, the local calendar date; in UTC they ran on 2026-11-30.",
              "- Not app runs: " + doc["notes"][1].split(": ", 1)[1], ""]
    (OUT / "attempts.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
