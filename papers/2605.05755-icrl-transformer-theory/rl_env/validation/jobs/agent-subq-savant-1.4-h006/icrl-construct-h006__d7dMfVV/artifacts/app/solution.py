import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    d = int(spec["d"])
    m = int(spec["m"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"]))
              for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x0, _ = blocks["x"]
    xn0, _ = blocks["xn"]
    r0, _ = blocks["r"]
    g0, _ = blocks["g"]
    one0, _ = blocks["one"]
    lam0, _ = blocks["lam"]
    w0, _ = blocks["w"]

    # C_j^T P q must equal delta_j = r_j + w.xn_j - w.x_j
    # (xn_j is already discounted in this spec).
    P[r0, one0] = 1.0
    next_factor = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    for k in range(d):
        P[xn0 + k, w0 + k] = next_factor
        P[x0 + k, w0 + k] = -1.0

    # The layer divides by n, so include n*c in V when c is the
    # normalization factor from the spec (1/n for mean, 1 for sum).
    c = 1.0 / n if spec["normalization"] == "mean" else 1.0
    scale = float(n) * c

    if spec["algorithm"] == "sarsa":
        alpha = float(spec["alpha"])
        for k in range(d):
            V[w0 + k, x0 + k] = alpha * scale
    else:
        alpha = float(spec["alpha"])
        beta = float(spec["beta"])
        for k in range(m):
            V[lam0 + k, g0 + k] = alpha * scale
        for k in range(d):
            V[w0 + k, x0 + k] = beta * scale

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
