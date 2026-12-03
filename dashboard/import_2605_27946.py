"""2605.27946 (sgprop): every run of the 40-seed sweep, the Table 4 rerun on T4 and the open lead.

Sources (committed, papers/2605.27946-synthetic-gradients-bandit/):
- metrics: results/modal/<sweep>/.../runs_long.csv (one row per run and evaluation step: reward, mse)
- hardware per run: results/modal/<sweep>_runs.jsonl (`hw`: cpu2 or t4)
- entry point and hardware of the sweep: first line of logs/modal/<sweep>_<time>.log
- policy lr: modal_app.py (`POLICY_LR` for the `table4` and `seeds` entry points; the default of
  `lead_policy_lr(policy_lr=...)` for the open lead)

Run name: <sweep>/<variant>/<sg lr>/s<seed:02d> (backprop: <sweep>/backprop/s<seed:02d>).
Metrics at steps 200, 400, ..., 1000: eval/reward (clean evaluation reward), eval/grad_mse
(per-sample gradient-estimation MSE, not scaled by 10^3).
"""

import csv
import json
import re

from common import RunSpec, Sources

PAPER = "2605.27946"
PROJECT = "2605_27946-sgprop"  # Trackio keeps only [A-Za-z0-9_-] in project names
P = "papers/2605.27946-synthetic-gradients-bandit"
SWEEPS = [  # (sweep, metrics csv, run list, progress log)
    ("seeds_cpu2", f"{P}/results/modal/seeds_cpu2/analysis/runs_long.csv",
     f"{P}/results/modal/seeds_cpu2_runs.jsonl", f"{P}/logs/modal/seeds_cpu2_2026-12-02T011923Z.log"),
    ("table4_t4", f"{P}/results/modal/table4_t4/ours/results/analysis/all_runs_long.csv",
     f"{P}/results/modal/table4_t4_runs.jsonl", f"{P}/logs/modal/table4_t4_2026-12-02T011923Z.log"),
    ("seeds_cpu2_plr3e-3", f"{P}/results/modal/seeds_cpu2_plr3e-3/analysis/runs_long.csv",
     f"{P}/results/modal/seeds_cpu2_plr3e-3_runs.jsonl",
     f"{P}/logs/modal/seeds_cpu2_plr3e-3_2026-12-03T044924Z.log"),
]
MODAL_APP = f"{P}/modal_app.py"
# HARDWARE in modal_app.py: t4 = T4 GPU, 1 CPU core; cpu2 = 1 CPU core (2 vCPU), 2 threads.
HARDWARE = {"t4": "Modal T4 GPU", "cpu2": "Modal CPU, 1 core, 2 threads"}


def policy_lrs(src: Sources) -> dict:
    text = src.use(MODAL_APP).read_text()
    default = re.search(r'^POLICY_LR = "([0-9.e-]+)"', text, re.M).group(1)
    lead = re.search(r'def lead_policy_lr\(.*?policy_lr: str = "([0-9.e-]+)"', text, re.S).group(1)
    return {"table4": float(default), "seeds": float(default), "lead_policy_lr": float(lead)}


def build_runs() -> list[RunSpec]:
    runs = []
    for sweep, csv_path, jsonl_path, log_path in SWEEPS:
        src = Sources()
        rows = list(csv.DictReader(open(src.use(csv_path))))
        meta = {(r["variant"], r["sg_lr"], int(r["seed"])): r
                for r in map(json.loads, open(src.use(jsonl_path)))}
        head = open(src.use(log_path)).readline()
        m = re.search(r"\] (\w+): sweep=(\S+) hw=(\w+)", head)
        entry, log_sweep, log_hw = m.groups()
        assert log_sweep == sweep, (log_sweep, sweep)
        plr = policy_lrs(src)[entry]
        base = {"paper": PAPER, **src.config()}
        by_run: dict = {}
        for r in rows:
            if r.get("sweep", sweep) != sweep:
                raise ValueError(f"{csv_path}: row of sweep {r['sweep']}")
            key = (r["variant"], r["sg_lr"], int(r["seed"]))
            if key not in by_run:
                variant, sg_lr, seed = key
                hw = meta[key]["hw"]
                assert hw == log_hw and meta[key]["status"] == "ok", (key, hw, log_hw)
                name = (f"{sweep}/backprop/s{seed:02d}" if variant == "backprop"
                        else f"{sweep}/{variant}/{sg_lr}/s{seed:02d}")
                group = f"{sweep}/backprop" if variant == "backprop" else f"{sweep}/{variant}/{sg_lr}"
                cfg = {"sweep": sweep, "variant": variant, "sg_lr": sg_lr, "policy_lr": plr,
                       "seed": seed, "hardware": HARDWARE[hw], **base}
                by_run[key] = RunSpec(name=name, config=cfg, group=group)
            run = by_run[key]
            run.add(int(r["step"]), "eval/reward", float(r["reward"]))
            run.add(int(r["step"]), "eval/grad_mse", float(r["mse"]))
        if set(by_run) != set(meta):
            raise ValueError(f"{sweep}: runs in the csv and the run list differ")
        runs += [by_run[k] for k in sorted(by_run, key=lambda k: by_run[k].name)]
    return runs


if __name__ == "__main__":
    from build import main
    main([PAPER])
