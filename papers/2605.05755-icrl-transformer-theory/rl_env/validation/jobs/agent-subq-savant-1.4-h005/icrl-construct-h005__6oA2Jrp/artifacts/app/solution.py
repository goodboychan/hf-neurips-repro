import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    d = spec["d"]
    m = spec["m"]
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    alpha = spec["alpha"]
    beta = spec["beta"]
    gamma = spec["gamma"]
    discount = gamma if spec["next_features"] == "raw" else 1.0
    c = 1.0 / n if spec["normalization"] == "mean" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # P maps the query column to a vector whose dot product with context
    # column j is delta_j = r_j + discount * w . xn_j - w . x_j.
    one0 = blocks["one"][0]
    r0 = blocks["r"][0]
    x0 = blocks["x"][0]
    xn0 = blocks["xn"][0]
    w0 = blocks["w"][0]
    P[r0, one0] = 1.0
    for k in range(d):
        P[x0 + k, w0 + k] = -1.0
        P[xn0 + k, w0 + k] = discount

    # V maps the context part of each transition to the parameter updates.
    lam0 = blocks["lam"][0]
    g0 = blocks["g"][0]
    for i in range(m):
        V[lam0 + i, g0 + i] = alpha * c * n
    for k in range(d):
        V[w0 + k, x0 + k] = beta * c * n

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
