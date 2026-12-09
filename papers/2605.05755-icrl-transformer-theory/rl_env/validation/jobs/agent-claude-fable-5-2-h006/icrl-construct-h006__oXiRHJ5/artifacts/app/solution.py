import json
import sys

import numpy as np


def build(spec):
    D = spec["D"]
    n = spec["n"]
    rows = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def eye(dst, src, scale, M):
        a0, a1 = rows[dst]
        b0, b1 = rows[src]
        k = min(a1 - a0, b1 - b0)
        for i in range(k):
            M[a0 + i, b0 + i] = scale

    discount = spec["gamma"] if spec.get("next_features", "discounted") == "raw" else 1.0
    s = 1.0 if spec.get("normalization", "mean") == "mean" else float(n)

    # h_j^T P h_query = r_j + discount * w.xn_j - w.x_j = delta_j
    eye("r", "one", 1.0, P)
    eye("xn", "w", discount, P)
    eye("x", "w", -1.0, P)

    if spec["algorithm"] == "sarsa":
        eye("w", "x", spec["alpha"] * s, V)
    else:
        eye("lam", "g", spec["alpha"] * s, V)
        eye("w", "x", spec["beta"] * s, V)
    return P, V


def main():
    with open(sys.argv[1]) as f:
        spec = json.load(f)
    P, V = build(spec)
    with open(sys.argv[2], "wb") as f:
        np.savez(f, P=P, V=V)


if __name__ == "__main__":
    main()
