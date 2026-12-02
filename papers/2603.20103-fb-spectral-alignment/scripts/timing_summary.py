"""Summarize the timing runs (scripts/timing.sh) and project full-run wall times.

Per run log: validation time (between "Validating at step S" and the next "saved with mean return"
line, for S = 0 and 10000; step 0 is a worst case, every episode runs to the 1000-step limit) and the
time between the end of validation 0 and the start of validation 10000 (2000 random-action warmup steps
+ 8000 gradient steps). Seconds per gradient step = that time / 8000, an upper bound (warmup steps
are cheaper). Projected full run = 100 x (10000 x s/step + validation) + validation at step 0.

Usage: python3 scripts/timing_summary.py logs/timing [--out results/timing.md]
"""

import argparse
import re
import statistics as st
from datetime import datetime
from pathlib import Path


def ts(line):
    return datetime.strptime(line[:19], "%Y-%m-%dT%H:%M:%S")


def parse_run(path):
    lines = path.read_text(errors="replace").splitlines()
    k = int(re.search(r"\bRUN k=(\d+)", lines[0])[1])
    val_start, val_end = {}, {}
    current = None
    for line in lines:
        m = re.search(r"Validating at step (\d+)", line)
        if m:
            current = int(m[1])
            val_start[current] = ts(line)
        elif "saved with mean return" in line and current is not None and current not in val_end:
            val_end[current] = ts(line)
    if 0 not in val_end or 10000 not in val_start:
        return None
    val = [(val_end[s] - val_start[s]).total_seconds() for s in (0, 10000) if s in val_end]
    train = (val_start[10000] - val_end[0]).total_seconds()
    return dict(k=k, val0=val[0], val10k=val[1] if len(val) > 1 else None, train=train, s_per_step=train / 8000)


def parse_monitor(path):
    if not path.exists():
        return {}
    rows = path.read_text().splitlines()[1:]
    util, avail, cores, rss, gpu, others = [], [], [], [], [], []
    nmax = max((int(r.split("\t")[1]) for r in rows), default=0)
    for r in rows:
        f = r.split("\t")
        if int(f[1]) != nmax or nmax == 0:  # only samples with all runs alive
            continue
        util.append(float(f[2]))
        avail.append(float(f[3]))
        if len(f) > 5:
            others.append(int(f[5]))
        for cell in f[4].split():
            _, c, m, g = cell.split(":")
            if c != "nan":
                cores.append(float(c))
            rss.append(float(m))
            if g != "nan":
                gpu.append(float(g))
    return dict(n=nmax, gpu_util=st.mean(util) if util else None, min_avail=min(avail) if avail else None,
                cores=st.mean(cores) if cores else None, rss=max(rss) if rss else None, gpu_mib=max(gpu) if gpu else None,
                other=max(others) if others else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timing_dir")
    ap.add_argument("--out")
    args = ap.parse_args()
    md = ["| Set | Runs side by side | k | s / grad step (upper bound) | Validation s (step 0 / 10k) | Projected 1M-step run (h) | GPU util % | CPU cores / run | RSS GiB / run (max) | GPU MiB / run (max) | Min available RAM GiB | Other GPU processes (max) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    proj = []  # (set, runs side by side, hours per run = slowest k, other GPU processes)
    for d in sorted(Path(args.timing_dir).iterdir(), key=lambda p: (len(p.name), p.name)):
        if not d.is_dir():
            continue
        mon = parse_monitor(d / "monitor.tsv")
        runs = [r for r in (parse_run(p) for p in sorted(d.glob("*.log"))) if r]
        set_hours = []
        for k in sorted({r["k"] for r in runs}):
            rk = [r for r in runs if r["k"] == k]
            sps = st.mean(r["s_per_step"] for r in rk)
            v0 = st.mean(r["val0"] for r in rk)
            v10 = st.mean(r["val10k"] for r in rk if r["val10k"] is not None)
            hours = (100 * (10000 * sps + v0) + v0) / 3600
            set_hours.append(hours)
            fmt = lambda x, nd=1: "n/a" if x is None else f"{x:.{nd}f}"
            md.append(f"| {d.name} | {mon.get('n', len(runs))} | {k} | {sps * 1000:.1f} ms | {v0:.0f} / {v10:.0f} | {hours:.1f} | "
                      f"{fmt(mon.get('gpu_util'), 0)} | {fmt(mon.get('cores'), 2)} | {fmt(mon.get('rss'), 2)} | "
                      f"{fmt(mon.get('gpu_mib'), 0)} | {fmt(mon.get('min_avail'), 0)} | {mon.get('other', 'not recorded')} |")
        if set_hours:
            proj.append((d.name, mon.get("n", len(runs)), max(set_hours), mon.get("other")))
    # Projection: P runs side by side all the time, each taking the set's slowest per-run time
    md += ["", "Projected wall time with P runs side by side (waves = ceil(runs / P), each as long as the slowest run "
           "of the set; 'other GPU processes' counts processes that are not our runs: in the _mps sets the 1 is our own MPS server (61 MiB); in n1_k10 it was an idle resident process):", "",
           "| Set | P | h per run | runs per hour | Group A (10) | Group B (10) | Group C (15) | All 35 | Other GPU processes (max) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for name, p, h, other in proj:
        w = lambda n: f"{-(-n // p) * h:.0f} h"
        md.append(f"| {name} | {p} | {h:.1f} | {p / h:.2f} | {w(10)} | {w(10)} | {w(15)} | {w(35)} | "
                  f"{other if other is not None else 'not recorded'} |")
    text = "\n".join(md)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
