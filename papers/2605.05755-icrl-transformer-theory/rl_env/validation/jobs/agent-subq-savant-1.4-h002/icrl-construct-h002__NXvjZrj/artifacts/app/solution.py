import json
import sys

import numpy as np


def main():
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        spec = json.load(f)
    out_path = sys.argv[2]

    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    beta = float(spec["beta"])
    gamma = float(spec["gamma"])

    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

    def sl(name):
        return slice(*rows[name])

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    d = rows["x"][1] - rows["x"][0]
    m = rows["g"][1] - rows["g"][0]

    # P makes (H^T P H)[j, query] equal to
    # r_j + discount * w . xn_j - w . x_j, and makes the query-query entry zero.
    discount = gamma if spec["next_features"] == "raw" else 1.0
    P[sl("x"), sl("w")] = -np.eye(d)
    P[sl("xn"), sl("w")] = discount * np.eye(d)
    P[sl("r"), sl("one")] = 1.0

    # The layer already contains a factor 1/n.  For mean normalization the
    # desired update has an additional 1/n; for sum normalization it does not.
    c = 1.0 / n if spec["normalization"] == "mean" else 1.0
    scale = n * c
    V[sl("w"), sl("x")] = scale * beta * np.eye(d)
    V[sl("lam"), sl("g")] = scale * alpha * np.eye(m)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
