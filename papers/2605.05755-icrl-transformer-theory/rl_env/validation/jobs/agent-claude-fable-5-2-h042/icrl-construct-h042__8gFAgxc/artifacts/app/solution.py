#!/usr/bin/env python3
"""Analytic P, V for a one-layer linear-attention transformer doing one SARSA (TD) update.

Layer: out = H + (1/n) * V H (H^T P H).
Query column: h_q + (1/n) * V * sum_k h_k (h_k^T P h_q).

P is chosen so that h_j^T P h_q = r_j + g * (xn_j . w) - x_j . w = delta_j
(g = gamma for raw next features, 1 for discounted ones), and it is 0 for k = query
because the query column has zero r, xn and x blocks.
V is chosen so that the w rows receive c * sum_j delta_j x_j, with c = alpha * n for
"sum" normalization (cancelling the layer's 1/n) and c = alpha for "mean".
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    d = int(spec["d"])
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    x0 = rows["x"][0]
    xn0 = rows["xn"][0]
    w0 = rows["w"][0]
    r0 = rows["r"][0]
    one0 = rows["one"][0]

    g = gamma if spec.get("next_features", "raw") == "raw" else 1.0
    c = alpha * n if spec.get("normalization", "sum") == "sum" else alpha

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    idx = np.arange(d)
    P[r0, one0] = 1.0
    P[xn0 + idx, w0 + idx] = g
    P[x0 + idx, w0 + idx] = -1.0
    V[w0 + idx, x0 + idx] = c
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
