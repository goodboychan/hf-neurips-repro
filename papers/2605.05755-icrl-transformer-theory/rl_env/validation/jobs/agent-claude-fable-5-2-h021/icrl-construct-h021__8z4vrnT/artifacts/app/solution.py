#!/usr/bin/env python3
"""Build P, V so that one linear-attention layer performs one in-context SARSA / actor-critic update.

out = H + (1/n) V H (H^T P H).  For the query column q:
    out[:, q] = h_q + (1/n) sum_j (V h_j) (h_j^T P h_q)
P is chosen so that h_j^T P h_q = r_j + discount * xn_j.w - x_j.w = delta_j (and 0 for j = q),
V so that V h_j = step * n * c * x_j placed in the rows of w (and 0 for j = q).
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    discount = float(spec["gamma"]) if spec.get("next_features", "raw") == "raw" else 1.0
    c = 1.0 / n if spec.get("normalization", "mean") == "mean" else 1.0
    scale = c * n  # cancels the layer's 1/n

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x0, x1 = rows["x"]
    xn0, xn1 = rows["xn"]
    r0, _ = rows["r"]
    w0, w1 = rows["w"]
    o0, _ = rows["one"]
    d = x1 - x0
    idx = np.arange(d)

    # h_j^T P h_q = r_j * 1 + discount * xn_j . w - x_j . w
    P[r0, o0] = 1.0
    P[xn0 + idx, w0 + idx] = discount
    P[x0 + idx, w0 + idx] = -1.0

    algo = spec.get("algorithm", "sarsa")
    if algo == "sarsa":
        V[w0 + idx, x0 + idx] = float(spec["alpha"]) * scale
    else:
        V[w0 + idx, x0 + idx] = float(spec["beta"]) * scale
        g0, g1 = rows["g"]
        l0, l1 = rows["lam"]
        m = g1 - g0
        jdx = np.arange(m)
        V[l0 + jdx, g0 + jdx] = float(spec["alpha"]) * scale
    return P, V


def main(argv):
    spec_path, out_path = argv[1], argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    P, V = build(spec)
    with open(out_path, "wb") as f:
        np.savez(f, P=P, V=V)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
