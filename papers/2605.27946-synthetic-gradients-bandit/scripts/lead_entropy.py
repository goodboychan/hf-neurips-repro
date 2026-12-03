"""Policy entropy in the open-lead runs (policy lr 3e-3) and in run B (policy lr 1e-3); descriptive only.

Written after the lead's result (scripts/lead_policy_lr.py, decision fixed before the runs), to show why
sg_same at policy lr 3e-3 falls behind: with small SG lrs the policy collapses to near-zero entropy on most
seeds. Not part of any decision rule.

Reads the per-run evaluations.csv files (column policy_entropy, first scope row of each step) from local
copies of the two sweeps: local/modal/<sweep>/ as written by modal_app.py, or the same folders under modal/
in the dataset chans/sgprop-mnist-bandit-repro.

Usage (from the paper folder):
  python scripts/lead_entropy.py [--lead local/modal/seeds_cpu2_plr3e-3] [--runb local/modal/seeds_cpu2]
"""
import argparse
from pathlib import Path

import pandas as pd

LRS = ["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"]
LOW = 0.1  # "collapsed": entropy below 0.1 nats (uniform over 10 actions is 2.30)


def table(root, variant, lr_dir):
    rows = []
    for f in sorted((Path(root) / variant).glob(f"seed_*/{lr_dir}/evaluations.csv")):
        d = pd.read_csv(f)
        d = d[d["scope"] == d["scope"].iloc[0]]
        for step in (600, 1000):
            r = d[d["step"] == step].iloc[0]
            rows.append({"step": step, "entropy": r["policy_entropy"], "reward": r["eval_reward"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", default="local/modal/seeds_cpu2_plr3e-3")
    ap.add_argument("--runb", default="local/modal/seeds_cpu2")
    a = ap.parse_args()
    print(f"| run | policy lr | SG lr | seeds | entropy, step 1000 (mean) | seeds with entropy < {LOW} at step 1000 "
          "| reward, step 1000 (mean) |")
    print("|---|---|---|---|---|---|---|")
    t = table(a.runb, "backprop", "sg_lr_none")
    t = t[t["step"] == 1000]
    print(f"| run B, backprop | 1e-3 | – | {len(t)} | {t['entropy'].mean():.3f} | {(t['entropy'] < LOW).sum()} "
          f"| {t['reward'].mean():.3f} |")
    for name, root, plr in (("run B, sg_same", a.runb, "1e-3"), ("lead, sg_same", a.lead, "3e-3")):
        for lr in LRS:
            t = table(root, "sg_same", f"sg_lr_{lr}")
            t = t[t["step"] == 1000]
            print(f"| {name} | {plr} | {lr} | {len(t)} | {t['entropy'].mean():.3f} | {(t['entropy'] < LOW).sum()} "
                  f"| {t['reward'].mean():.3f} |")


if __name__ == "__main__":
    main()
