import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    d = int(spec["d"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])

    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    r0, _ = blocks["r"]
    xn0, _ = blocks["xn"]
    x0, _ = blocks["x"]
    w0, _ = blocks["w"]
    one0, _ = blocks["one"]

    discount = gamma if spec["next_features"] == "raw" else 1.0
    c = 1.0 / n if spec["normalization"] == "mean" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # (H^T P H)[j, query] = r_j + discount * w . xn_j - w . x_j = delta_j
    P[r0, one0] = 1.0
    for k in range(d):
        P[xn0 + k, w0 + k] = discount
        P[x0 + k, w0 + k] = -1.0

    # At the w rows: (1/n) * sum_j (V H)[:, j] * delta_j = alpha * c * sum_j delta_j x_j
    step = alpha * c * n
    for k in range(d):
        V[w0 + k, x0 + k] = step

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
