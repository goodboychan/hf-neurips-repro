import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def sl(name):
        return slice(*blocks[name])

    # Context-to-query score: r + w·xn - w·x. The next features
    # are discounted already in this spec, but support raw-feature specs too.
    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0
    P[sl("xn"), sl("w")] = discount * np.eye(blocks["xn"][1] - blocks["xn"][0])
    P[sl("x"), sl("w")] = -np.eye(blocks["x"][1] - blocks["x"][0])
    P[sl("r"), sl("one")] = 1.0

    # The layer itself divides by n. Compensate according to requested
    # mean (1/n) or sum normalization in the classical update.
    norm_factor = 1.0 if spec["normalization"] == "mean" else float(n)
    V[sl("lam"), sl("g")] = (spec["alpha"] * norm_factor) * np.eye(
        blocks["lam"][1] - blocks["lam"][0]
    )
    V[sl("w"), sl("x")] = (spec["beta"] * norm_factor) * np.eye(
        blocks["w"][1] - blocks["w"][0]
    )

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
