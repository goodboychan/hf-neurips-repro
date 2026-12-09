import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    blocks = {b["name"]: b for b in spec["blocks"]}
    D = int(spec["D"])
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def start(name):
        return int(blocks[name]["start"])

    d = int(spec["d"])
    # Attention score for context j: r_j + w · xn_j - w · x_j.
    P[start("r"), start("one")] = 1.0
    next_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    for i in range(d):
        P[start("xn") + i, start("w") + i] = next_scale
        P[start("x") + i, start("w") + i] = -1.0

    # The layer has a fixed 1/n multiplier. Compensate for sum normalization.
    norm_scale = 1.0 if spec["normalization"] == "mean" else float(spec["n"])
    actor_scale = float(spec["alpha"]) * norm_scale
    critic_scale = float(spec["beta"]) * norm_scale
    m = int(spec["m"])
    for i in range(m):
        V[start("lam") + i, start("g") + i] = actor_scale
    for i in range(d):
        V[start("w") + i, start("x") + i] = critic_scale

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
