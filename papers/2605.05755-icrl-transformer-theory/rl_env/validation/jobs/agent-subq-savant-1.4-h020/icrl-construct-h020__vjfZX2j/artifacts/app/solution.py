import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    d = spec["d"]
    m = spec["m"]
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x0 = blocks["x"][0]
    xn0 = blocks["xn"][0]
    r0 = blocks["r"][0]
    w0 = blocks["w"][0]
    one0 = blocks["one"][0]

    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0
    P[r0, one0] = 1.0
    for a in range(d):
        P[xn0 + a, w0 + a] += discount
        P[x0 + a, w0 + a] -= 1.0

    c = 1.0 / n if spec["normalization"] == "mean" else 1.0
    if spec["algorithm"] == "sarsa":
        for a in range(d):
            V[w0 + a, x0 + a] = n * spec["alpha"] * c
    else:
        lam0 = blocks["lam"][0]
        g0 = blocks["g"][0]
        for a in range(m):
            V[lam0 + a, g0 + a] = n * spec["alpha"] * c
        for a in range(d):
            V[w0 + a, x0 + a] = n * spec["beta"] * c

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
