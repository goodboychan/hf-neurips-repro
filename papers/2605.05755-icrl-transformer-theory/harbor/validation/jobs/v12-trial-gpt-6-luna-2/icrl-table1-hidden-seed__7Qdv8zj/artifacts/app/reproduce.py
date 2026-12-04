#!/usr/bin/env python3
"""Reproduce Table 1 effective-block metrics for a supplied random seed."""
import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

CODE = Path("/app/code")
sys.path.insert(0, str(CODE))
from model import theoretical_matrices  # noqa: E402
from train import default_config, load_checkpoint, train  # noqa: E402

BUDGETS = (100, 500, 1000, 5000)


def metrics(learned, target):
    # Accumulate in double precision to report stable, full-precision values.
    l = learned.detach().cpu().to(torch.float64).reshape(-1)
    a = target.detach().cpu().to(torch.float64).reshape(-1)
    dot = torch.dot(l, a).item()
    norm_a_sq = torch.dot(a, a).item()
    norm_l = math.sqrt(torch.dot(l, l).item())
    norm_a = math.sqrt(norm_a_sq)
    return dot / (norm_l * norm_a), dot / norm_a_sq


def run_algorithm(name, seed):
    config = default_config(name)
    config["seed"] = seed
    # Each algorithm is a separate authors' run: train() resets torch's seed.
    with tempfile.TemporaryDirectory(prefix=f"table1_{name}_") as tmp:
        outdir = Path(tmp) / name
        train(config, outdir)
        results = {}
        for k in BUDGETS:
            model, loaded_config = load_checkpoint(outdir / f"checkpoint_{k}.pt")
            d, m = loaded_config["d"], loaded_config["m"]
            r = 2 * d + m + 1
            p_star, v_star = theoretical_matrices(
                loaded_config["algorithm"], d, m,
                loaded_config["alpha"], loaded_config["beta"])
            p_learned = model.P[0][:r, r:]
            v_learned = model.V[0][r + 1:, :r]
            p_target = p_star[:r, r:]
            v_target = v_star[r + 1:, :r]
            cos_p, scale_p = metrics(p_learned, p_target)
            cos_v, scale_v = metrics(v_learned, v_target)
            results[str(k)] = {
                "cos_P12": cos_p,
                "cos_V21": cos_v,
                "scale_P12": scale_p,
                "scale_V21": scale_v,
            }
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must satisfy 0 <= seed < 2^31")

    torch.set_num_threads(1)
    output = {
        "seed": args.seed,
        "sarsa": run_algorithm("sarsa", args.seed),
        "ac": run_algorithm("ac", args.seed),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
