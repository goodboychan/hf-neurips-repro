#!/usr/bin/env python3
"""Closed-form weights for a one-layer linear-attention transformer that performs one
SARSA (or actor-critic) batch update in context.

Layer: out = H + (1/n) * V @ H @ (H.T @ P @ H)

Query column  h_q = (one=1, w, [lam]) and zeros elsewhere.
Context column h_j = (x_j, xn_j, r_j, [g_j], aux_j) and zeros elsewhere.

P is chosen so that h_j^T P h_q = r_j + g * w.xn_j - w.x_j = delta_j, and h_q^T P h_q = 0:
    P[r, one] = 1,  P[xn, w] = g * I,  P[x, w] = -I
V is chosen so that (V h_j) holds step * n * c * x_j in the rows of w (and g_j in the rows of lam):
    V[w, x] = step_w * c * n * I   (and V[lam, g] = step_lam * c * n * I for actor-critic)
Then the query column of out, at the rows of w, equals w + step * c * sum_j delta_j x_j.
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    algo = spec.get("algorithm", "sarsa")
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    disc = gamma if spec.get("next_features", "discounted") == "raw" else 1.0
    c = 1.0 / n if spec.get("normalization", "sum") == "mean" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    one0 = rows["one"][0]
    r0 = rows["r"][0]
    x0, x1 = rows["x"]
    xn0, _ = rows["xn"]
    w0, _ = rows["w"]
    d = x1 - x0

    # scores[j, q] = h_j^T P h_q = delta_j
    P[r0, one0] = 1.0
    for i in range(d):
        P[xn0 + i, w0 + i] = disc
        P[x0 + i, w0 + i] = -1.0

    if algo == "sarsa":
        step_w = alpha
    else:
        step_w = float(spec["beta"])
        g0, g1 = rows["g"]
        lam0, _ = rows["lam"]
        for i in range(g1 - g0):
            V[lam0 + i, g0 + i] = alpha * c * n

    for i in range(d):
        V[w0 + i, x0 + i] = step_w * c * n

    return P, V


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    P, V = build(spec)
    with open(out_path, "wb") as f:
        np.savez(f, P=P, V=V)


if __name__ == "__main__":
    main()
