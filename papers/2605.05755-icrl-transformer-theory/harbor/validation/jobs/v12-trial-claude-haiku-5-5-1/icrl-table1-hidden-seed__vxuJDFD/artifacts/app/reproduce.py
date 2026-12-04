import argparse
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, "/app/code")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import train as T  # noqa: E402
from model import theoretical_matrices  # noqa: E402

torch.set_num_threads(1)

BUDGETS = (100, 500, 1000, 5000)


def block_metrics(model, config):
    d, m = config["d"], config["m"]
    r = 2 * d + m + 1
    P, V = theoretical_matrices(config["algorithm"], d, m, config["alpha"], config["beta"])
    pairs = (
        (model.P[0][:r, r:], P[:r, r:]),
        (model.V[0][r + 1:, :r], V[r + 1:, :r]),
    )
    result = {}
    for name, (learned, target) in zip(("P12", "V21"), pairs):
        L = learned.detach().double().cpu().numpy().ravel()
        A = target.detach().double().cpu().numpy().ravel()
        inner = float(np.dot(L, A))
        nL = float(np.linalg.norm(L))
        nA = float(np.linalg.norm(A))
        result["cos_" + name] = inner / (nL * nA)
        result["scale_" + name] = inner / (nA * nA)
    return result


def run_algorithm(experiment, seed):
    config = T.default_config(experiment)
    config["seed"] = seed
    work = tempfile.mkdtemp(prefix="repro_" + experiment + "_", dir="/tmp")
    out_dir = os.path.join(work, "run")
    T.train(config, out_dir)
    results = {}
    for K in BUDGETS:
        model, cfg = T.load_checkpoint(os.path.join(out_dir, "checkpoint_%d.pt" % K))
        results[str(K)] = block_metrics(model, cfg)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = {"seed": args.seed}
    out["sarsa"] = run_algorithm("sarsa", args.seed)
    out["ac"] = run_algorithm("ac", args.seed)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
