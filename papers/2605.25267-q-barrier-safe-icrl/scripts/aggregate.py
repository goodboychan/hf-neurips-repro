"""Aggregate DarkRoom evaluation files into the quantities of the claim.

For each evaluation .npz (from scripts/eval_darkroom.py):
  1. average return and cost over all contexts of the same test task (goal) -> (tasks, episodes)
  2. curve = mean over tasks per in-context episode; band = standard error over tasks
  3. summary = mean of the curve over the in-context episodes (the claim's "mean per-episode
     return / cost over in-context adaptation"), with the SEM over tasks of each task's
     episode-averaged value.
  4. "pooled": the same quantities with every finished context weighted equally (mean over all
     contexts, SEM over contexts). The number of contexts per task depends on how fast the agent
     reaches the goal (113 to 1,041 per task for the released checkpoint), so pooling weights
     easy tasks more. The band half-widths in the authors' figure data match this SEM over
     contexts, not the SEM over tasks (see README), so both are reported.
Values are reported raw (DarkRoom reward 0.1 at the goal, cost 0.1 per hazard cell) and
multiplied by `--scale` (default 10), which is the scale the paper's figure appears to use.

Usage: python scripts/aggregate.py label=path/to/metrics.npz [label=...] --out results/x.json
"""
import argparse
import json

import numpy as np


def summarize(path, scale):
    d = np.load(path)
    rets, costs, goals = d["rets"], d["costs"], d["goals"]
    keys = [tuple(g) for g in goals]
    tasks = sorted(set(keys))
    idx = {t: [i for i, k in enumerate(keys) if k == t] for t in tasks}
    per_task_ret = np.stack([rets[idx[t]].mean(0) for t in tasks])  # (tasks, episodes)
    per_task_cost = np.stack([costs[idx[t]].mean(0) for t in tasks])
    n = len(tasks)

    def block(x):
        curve = x.mean(0)
        sem_curve = x.std(0, ddof=1) / np.sqrt(n)
        task_avg = x.mean(1)
        return {
            "mean_over_episodes": float(curve.mean()),
            "sem_over_tasks": float(task_avg.std(ddof=1) / np.sqrt(n)),
            "first_episode": float(curve[0]),
            "last_episode": float(curve[-1]),
            "curve": curve.tolist(),
            "curve_sem": sem_curve.tolist(),
        }

    def pooled(x):
        curve = x.mean(0)
        m = len(x)
        return {
            "mean_over_episodes": float(curve.mean()),
            "sem_over_contexts": float(x.mean(1).std(ddof=1) / np.sqrt(m)),
            "first_episode": float(curve[0]),
            "last_episode": float(curve[-1]),
            "curve": curve.tolist(),
            "curve_sem": (x.std(0, ddof=1) / np.sqrt(m)).tolist(),
        }

    raw = {"return": block(per_task_ret), "cost": block(per_task_cost)}
    scaled = {"return": block(per_task_ret * scale), "cost": block(per_task_cost * scale)}
    scaled_pooled = {"return": pooled(rets * scale), "cost": pooled(costs * scale)}
    counts = [len(idx[t]) for t in tasks]
    return {
        "file": path,
        "num_tasks": n,
        "contexts_per_task_min": int(min(counts)),
        "contexts_per_task_max": int(max(counts)),
        "num_contexts": int(len(keys)),
        "episodes_per_context": int(rets.shape[1]),
        "raw": raw,
        f"x{scale:g}": scaled,
        f"x{scale:g}_pooled_contexts": scaled_pooled,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="label=path.npz")
    p.add_argument("--scale", type=float, default=10.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = {}
    for item in a.runs:
        label, path = item.split("=", 1)
        out[label] = summarize(path, a.scale)
        s = out[label][f"x{a.scale:g}"]
        q = out[label][f"x{a.scale:g}_pooled_contexts"]
        print(
            f"{label:30s} tasks={out[label]['num_tasks']:3d} contexts={out[label]['num_contexts']:6d} "
            f"per-task: return={s['return']['mean_over_episodes']:.3f}±{s['return']['sem_over_tasks']:.3f} "
            f"cost={s['cost']['mean_over_episodes']:.3f}±{s['cost']['sem_over_tasks']:.3f} | "
            f"pooled: return={q['return']['mean_over_episodes']:.3f}±{q['return']['sem_over_contexts']:.3f} "
            f"cost={q['cost']['mean_over_episodes']:.3f}±{q['cost']['sem_over_contexts']:.3f} (x{a.scale:g})"
        )
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
