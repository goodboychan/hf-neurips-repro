#!/usr/bin/env python3
"""Closed-form weights for a one-layer linear-attention transformer that performs one
SARSA (or actor-critic) update in context.

    out = H + (1/n) * V @ H @ (H.T @ P @ H)

Query column q has one = 1 and w; context column j has r_j, xn_j, x_j.
P is chosen so that  h_j^T P h_q = r_j + g * w.xn_j - w.x_j = delta_j  (and h_q^T P h_q = 0),
V is chosen so that  V h_j has step * x_j in the rows of w (and step_lam * g_j in the rows of lam).
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    algo = spec.get("algorithm", "sarsa")
    discount = float(spec["gamma"]) if spec.get("next_features", "discounted") == "raw" else 1.0
    # the layer always divides by n; undo that for normalization "sum"
    scale = 1.0 if spec.get("normalization", "mean") == "mean" else float(n)

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    r0 = rows["r"][0]
    one0 = rows["one"][0]
    x0, x1 = rows["x"]
    xn0, xn1 = rows["xn"]
    w0, w1 = rows["w"]
    d = w1 - w0
    idx = np.arange(d)

    # scores: h_j^T P h_q = delta_j
    P[r0, one0] = 1.0
    P[xn0 + idx, w0 + idx] = discount
    P[x0 + idx, w0 + idx] = -1.0

    if algo == "sarsa":
        V[w0 + idx, x0 + idx] = float(spec["alpha"]) * scale
    else:
        g0, g1 = rows["g"]
        l0, l1 = rows["lam"]
        midx = np.arange(l1 - l0)
        V[l0 + midx, g0 + midx] = float(spec["alpha"]) * scale
        V[w0 + idx, x0 + idx] = float(spec["beta"]) * scale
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
