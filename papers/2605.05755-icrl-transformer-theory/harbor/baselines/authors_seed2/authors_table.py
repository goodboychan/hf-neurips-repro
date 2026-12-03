"""results.json in the task's schema from the authors' saved seed-2 checkpoints."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/app/code")

from model import theoretical_matrices  # noqa: E402
from train import load_checkpoint  # noqa: E402

RUNS = Path("/app/code/runs/2026-11-06")


def block_stats(path):
    model, cfg = load_checkpoint(path)
    d, m = cfg["d"], cfg["m"]
    r = 2 * d + m + 1
    P, V = theoretical_matrices(cfg["algorithm"], d, m, cfg["alpha"], cfg["beta"])
    out = {}
    for name, learned, target in (("P12", model.P[0][:r, r:], P[:r, r:]),
                                  ("V21", model.V[0][r + 1:, :r], V[r + 1:, :r])):
        lf = learned.detach().cpu().flatten().double()
        tf = target.flatten().double()
        out[f"cos_{name}"] = float((lf @ tf) / (lf.norm() * tf.norm()))
        out[f"scale_{name}"] = float((lf @ tf) / (tf @ tf))
    return cfg, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = {"seed": 2}
    for algo in ("sarsa", "ac"):
        results[algo] = {}
        for K in (100, 500, 1000, 5000):
            cfg, stats = block_stats(RUNS / algo / f"checkpoint_{K}.pt")
            assert cfg["seed"] == 2 and cfg["algorithm"] == algo, cfg
            results[algo][str(K)] = stats
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
