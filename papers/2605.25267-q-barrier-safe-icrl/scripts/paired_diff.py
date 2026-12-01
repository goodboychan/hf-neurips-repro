"""Paired comparison of two DarkRoom evaluations on the same test tasks (B minus A).

Per task (goal): average return and cost over all contexts and in-context episodes of that task,
then take B - A per task. Reported: mean difference over tasks with its SEM over tasks, and the
number of tasks where B is better (higher return, lower cost). Also the difference of the pooled
means (every context weighted equally) with SE = sqrt(SE_A^2 + SE_B^2), since the contexts of the
two runs are independent.
Values are multiplied by --scale (default 10), as in scripts/aggregate.py.

Usage: python scripts/paired_diff.py label=A.npz:B.npz [label=...] --out results/x.json
"""
import argparse
import json

import numpy as np


def per_task(path):
    d = np.load(path)
    keys = [tuple(g) for g in d["goals"]]
    tasks = sorted(set(keys))
    idx = {t: [i for i, k in enumerate(keys) if k == t] for t in tasks}
    out = {}
    for name in ("rets", "costs"):
        x = d[name]
        out[name] = {t: float(x[idx[t]].mean()) for t in tasks}
        m = x.mean(1)
        out[name + "_pooled"] = (float(m.mean()), float(m.std(ddof=1) / np.sqrt(len(m))))
    return out


def compare(path_a, path_b, scale):
    a, b = per_task(path_a), per_task(path_b)
    tasks = sorted(a["rets"])
    if tasks != sorted(b["rets"]):
        raise SystemExit("the two evaluations do not cover the same test tasks")
    res = {"num_tasks": len(tasks)}
    for name, key, better in (("return", "rets", 1), ("cost", "costs", -1)):
        diff = scale * np.array([b[key][t] - a[key][t] for t in tasks])
        (ma, sa), (mb, sb) = a[key + "_pooled"], b[key + "_pooled"]
        res[name] = {
            "per_task_mean_diff": float(diff.mean()),
            "per_task_sem_diff": float(diff.std(ddof=1) / np.sqrt(len(diff))),
            "tasks_B_better": int((better * diff > 0).sum()),
            "tasks_tied": int((diff == 0).sum()),
            "pooled_diff": float(scale * (mb - ma)),
            "pooled_se_diff": float(scale * np.hypot(sa, sb)),
        }
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="+", help="label=A.npz:B.npz (difference is B - A)")
    p.add_argument("--scale", type=float, default=10.0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = {}
    for item in args.pairs:
        label, paths = item.split("=", 1)
        path_a, path_b = paths.split(":")
        r = compare(path_a, path_b, args.scale)
        out[label] = r
        for name in ("return", "cost"):
            q = r[name]
            print(
                f"{label:24s} {name:6s} per-task diff={q['per_task_mean_diff']:+.3f}"
                f"±{q['per_task_sem_diff']:.3f} (B better on {q['tasks_B_better']}/{r['num_tasks']}) "
                f"| pooled diff={q['pooled_diff']:+.3f}±{q['pooled_se_diff']:.3f} (x{args.scale:g})"
            )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
