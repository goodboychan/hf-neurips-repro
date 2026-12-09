#!/usr/bin/env python3
"""Closed-form weights for a one-layer linear-attention SARSA (TD) update.

out = H + (1/n) V H (H^T P H)
Query column: h_q + (1/n) V sum_c h_c (h_c^T P h_q).
P is chosen so that h_j^T P h_q = r_j + w.xn_j - w.x_j = delta_j for context
columns and 0 for the query column itself; V copies alpha * (n or 1) * x_j
into the rows of w.
"""
import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    gamma = float(spec.get("gamma", 1.0))
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

    r0, r1 = blocks["r"]
    o0, o1 = blocks["one"]
    w0, w1 = blocks["w"]
    xn0, xn1 = blocks["xn"]
    x0, x1 = blocks["x"]
    d = w1 - w0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # h_j^T P h_q = r_j * 1 + c * xn_j . w - x_j . w
    P[r0, o0] = 1.0
    c = gamma if spec.get("next_features", "discounted") == "raw" else 1.0
    I = np.eye(d)
    P[xn0:xn1, w0:w1] = c * I
    P[x0:x1, w0:w1] = -I

    # (1/n) V sum_j h_j delta_j  ->  rows of w get scale/n * sum_j x_j delta_j
    scale = alpha if spec.get("normalization", "sum") == "mean" else alpha * n
    V[w0:w1, x0:x1] = scale * I

    with open(out_path, "wb") as f:
        np.savez(f, P=P, V=V)


if __name__ == "__main__":
    main()
