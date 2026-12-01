"""Text map of which test goals an agent ever reaches (DarkRoom, 17 x 17, start at the centre).

For each evaluation .npz, every test goal (row, column) is printed as
  '#'  the goal was reached in at least one context (some return on that task),
  '.'  never reached (zero return over all contexts and in-context episodes),
  'S'  the start cell (centre), ' ' no test goal there.
Row 0 is the top of the grid ("up" = row - 1, "right" = column + 1 in the environment).

Usage: python scripts/goal_map.py label=path.npz [label=...] [--size 17]
"""
import argparse

import numpy as np


def goal_map(path, size):
    d = np.load(path)
    keys = [tuple(int(v) for v in g) for g in d["goals"]]
    reached = {}
    for k, r in zip(keys, d["rets"]):
        reached[k] = reached.get(k, False) or bool(r.sum() > 0)
    grid = np.full((size, size), " ")
    grid[size // 2, size // 2] = "S"
    for (row, col), ok in reached.items():
        grid[row, col] = "#" if ok else "."
    return grid, sum(reached.values()), len(reached)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="label=path.npz")
    p.add_argument("--size", type=int, default=17)
    a = p.parse_args()
    maps = []
    for item in a.runs:
        label, path = item.split("=", 1)
        grid, n_ok, n = goal_map(path, a.size)
        maps.append((f"{label} ({n_ok}/{n} reached)", grid))
    width = max(a.size, max(len(t) for t, _ in maps)) + 3
    print("".join(t.ljust(width) for t, _ in maps).rstrip())
    for row in range(a.size):
        print("".join(("|" + "".join(g[row]) + "|").ljust(width) for _, g in maps).rstrip())


if __name__ == "__main__":
    main()
