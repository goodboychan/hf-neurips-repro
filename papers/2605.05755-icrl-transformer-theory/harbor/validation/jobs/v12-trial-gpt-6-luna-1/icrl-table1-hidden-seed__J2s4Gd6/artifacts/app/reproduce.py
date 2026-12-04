#!/usr/bin/env python3
"""Reproduce the Table 1 effective-block metrics for SARSA and actor-critic."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/app/code")
import train as authors_train  # noqa: E402
from model import theoretical_matrices  # noqa: E402

CHECKPOINTS = (100, 500, 1000, 5000)


def as_metrics(learned, construction):
    learned = learned.detach().cpu().numpy().astype(np.float64, copy=False)
    construction = construction.detach().cpu().numpy().astype(np.float64, copy=False)
    dot = float(np.sum(learned * construction, dtype=np.float64))
    norm_a_sq = float(np.sum(construction * construction, dtype=np.float64))
    norm_l = float(np.sqrt(np.sum(learned * learned, dtype=np.float64)))
    norm_a = float(np.sqrt(norm_a_sq))
    return {
        "cos": dot / (norm_l * norm_a),
        "scale": dot / norm_a_sq,
    }


def reproduce_algorithm(experiment, seed, parent):
    config = authors_train.default_config(experiment)
    config["seed"] = seed

    # train() writes checkpoints at each Table 1 budget. Keep its artifacts
    # isolated and disposable; only the requested JSON is retained.
    with tempfile.TemporaryDirectory(prefix=f"reproduce_{experiment}_", dir=parent) as work:
        authors_train.train(config, work)
        result = {}
        d, m = config["d"], config["m"]
        p_star, v_star = theoretical_matrices(
            config["algorithm"], d, m, config["alpha"], config["beta"]
        )
        for k in CHECKPOINTS:
            model, _ = authors_train.load_checkpoint(Path(work) / f"checkpoint_{k}.pt")
            r = model.r
            p_learned = model.P[0].detach()[:r, r:]
            v_learned = model.V[0].detach()[r + 1:, :r]
            p_ref = p_star[:r, r:]
            v_ref = v_star[r + 1:, :r]
            pm = as_metrics(p_learned, p_ref)
            vm = as_metrics(v_learned, v_ref)
            result[str(k)] = {
                "cos_P12": pm["cos"],
                "cos_V21": vm["cos"],
                "scale_P12": pm["scale"],
                "scale_V21": vm["scale"],
            }
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error("--seed must satisfy 0 <= seed < 2^31")

    # Small tensor operations dominate this workload; one thread avoids
    # oversubscription when separate verifier runs execute concurrently.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"seed": args.seed}
    data["sarsa"] = reproduce_algorithm("sarsa", args.seed, str(out.parent))
    data["ac"] = reproduce_algorithm("ac", args.seed, str(out.parent))
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
