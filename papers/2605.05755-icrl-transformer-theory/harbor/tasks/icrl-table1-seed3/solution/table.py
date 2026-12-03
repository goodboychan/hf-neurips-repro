"""Write /app/results.json from the seed-3 checkpoints (same computation as the reproduction's
run_all.py: block_stats). Cosines and scale factors are computed in float64 from the float32
weights; the blocks are the ones model.Transformer.cosine_similarity compares:
P12 = P[:r, r:], V21 = V[r+1:, :r], r = 2d + m + 1, against model.theoretical_matrices.
--seed is for the wrong-seed baseline only.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/app/code")

from model import theoretical_matrices  # noqa: E402
from train import load_checkpoint  # noqa: E402

BUDGETS = (100, 500, 1000, 5000)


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
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = {"seed": args.seed}
    for algo in ("sarsa", "ac"):
        results[algo] = {}
        for K in BUDGETS:
            cfg, stats = block_stats(args.runs / f"{algo}_seed{args.seed}" / f"checkpoint_{K}.pt")
            assert cfg["seed"] == args.seed and cfg["algorithm"] == algo, cfg
            results[algo][str(K)] = {k: stats[k] for k in ("cos_P12", "cos_V21", "scale_P12", "scale_V21")}
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
