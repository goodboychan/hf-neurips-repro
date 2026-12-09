import json
import sys

import numpy as np


def main():
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        spec = json.load(f)
    out_path = sys.argv[2]

    D = spec["D"]
    n = spec["n"]
    d = spec["d"]
    m = spec["m"]
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x0 = blocks["x"][0]
    w0 = blocks["w"][0]
    r0 = blocks["r"][0]
    g0 = blocks["g"][0]
    xn0 = blocks["xn"][0]
    one0 = blocks["one"][0]
    lam0 = blocks["lam"][0]

    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0
    c = 1.0 / n if spec["normalization"] == "mean" else 1.0

    # (P q)[r] = 1, (P q)[xn_i] = discount * w_i, (P q)[x_i] = -w_i.
    P[r0, one0] = 1.0
    for i in range(d):
        P[xn0 + i, w0 + i] = discount
        P[x0 + i, w0 + i] = -1.0

    # Route sum_j delta_j x_j to the w block and sum_j delta_j g_j to lam.
    for i in range(d):
        V[w0 + i, x0 + i] = n * c * spec["beta"]
    for i in range(m):
        V[lam0 + i, g0 + i] = n * c * spec["alpha"]

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
