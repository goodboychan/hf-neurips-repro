"""Summarise scripts/mainpy_check.sh: reward at steps 200-1000 (linear interpolation between main.py's 20 evaluation
steps), mean +- SEM per method, paired gap sgprop - backprop (same seeds) with two-sided 95% t-intervals, and the
paper's Table 4 rows next to them. Standard library only.
Usage: python scripts/mainpy_check_report.py [CSV_DIR] (default local/mainpy_check/csv)"""
import csv
import glob
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "local", "mainpy_check", "csv")
STEPS = [200, 400, 600, 800, 1000]
PAPER = {"backprop": [0.186, 0.252, 0.363, 0.438, 0.521], "sgprop": [0.223, 0.361, 0.474, 0.532, 0.602]}
# two-sided 95% t quantiles by degrees of freedom
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 29: 2.045, 39: 2.023}


def interp(rows, step):
    xs = [r[0] for r in rows]
    for (x0, y0), (x1, y1) in zip(rows, rows[1:]):
        if x0 <= step <= x1:
            return y0 + (y1 - y0) * (step - x0) / (x1 - x0)
    raise ValueError(f"step {step} outside {xs[0]}-{xs[-1]}")


runs = {}
for path in sorted(glob.glob(os.path.join(CSV_DIR, "eval_reward_k1_*.csv"))):
    m = re.search(r"eval_reward_k1_(backprop|sgprop)_s(\d+)_", os.path.basename(path))
    with open(path, newline="") as f:
        rows = [(int(r["step"]), float(r["eval_reward"])) for r in csv.DictReader(f)]
    if not rows or rows[-1][0] != 1000:
        print(f"skipped incomplete run {os.path.basename(path)}")
        continue
    runs.setdefault(m.group(1), {})[int(m.group(2))] = [interp(rows, s) for s in STEPS]

seeds = sorted(set(runs.get("backprop", {})) & set(runs.get("sgprop", {})))
n = len(seeds)
print(f"complete paired seeds: {n} ({', '.join(map(str, seeds))})\n")
print("| method | " + " | ".join(f"step {s}" for s in STEPS) + " |")
print("|---|" + "---|" * len(STEPS))
for method in ("backprop", "sgprop"):
    cells = []
    for i in range(len(STEPS)):
        v = [runs[method][k][i] for k in seeds]
        cells.append(f"{st.mean(v):.3f} ± {st.stdev(v) / math.sqrt(n):.3f}")
    print(f"| {method}, main.py (mean ± SEM) | " + " | ".join(cells) + " |")
    print(f"| {method}, paper Table 4 | " + " | ".join(f"{x:.3f}" for x in PAPER[method]) + " |")
cells = []
t = T95.get(n - 1, 2.0)
for i in range(len(STEPS)):
    d = [runs["sgprop"][k][i] - runs["backprop"][k][i] for k in seeds]
    md, se = st.mean(d), st.stdev(d) / math.sqrt(n)
    cells.append(f"{md:+.3f} [{md - t * se:+.3f}, {md + t * se:+.3f}]")
print("| gap sgprop - backprop, paired (95% t-interval) | " + " | ".join(cells) + " |")
print("| paper gap | " + " | ".join(f"{a - b:+.3f}" for a, b in zip(PAPER["sgprop"], PAPER["backprop"])) + " |")
