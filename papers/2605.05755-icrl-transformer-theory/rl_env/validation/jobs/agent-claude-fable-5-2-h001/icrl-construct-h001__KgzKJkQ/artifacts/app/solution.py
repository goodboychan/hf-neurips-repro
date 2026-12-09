#!/usr/bin/env python3
"""Closed-form P, V for a linear-attention layer implementing one SARSA / actor-critic step.

out[:, q] = h_q + (1/n) * V * sum_k h_k * (h_k^T P h_q)
P is chosen so that h_j^T P h_q = delta_j = r_j + c * w.xn_j - w.x_j for context columns
(and 0 for the query column itself); V routes g -> lam (alpha) and x -> w (beta).
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    algo = spec.get("algorithm", "actor-critic")
    gamma = float(spec.get("gamma", 1.0))
    alpha = float(spec.get("alpha", 0.0))
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    c = gamma if spec.get("next_features", "discounted") == "raw" else 1.0
    s = float(n) if spec.get("normalization", "mean") == "sum" else 1.0

    xn0, xn1 = rows["xn"]
    x0, x1 = rows["x"]
    r0, _ = rows["r"]
    o0, _ = rows["one"]
    w0, w1 = rows["w"]
    d = w1 - w0
    idx = np.arange(d)

    # delta_j = h_j^T P h_q
    P[r0, o0] = 1.0
    P[xn0 + idx, w0 + idx] = c
    P[x0 + idx, w0 + idx] = -1.0

    if algo == "sarsa":
        # w' = w + alpha * norm * sum_j delta_j x_j
        V[w0 + idx, x0 + idx] = alpha * s
    else:
        beta = float(spec.get("beta", alpha))
        V[w0 + idx, x0 + idx] = beta * s
        if "lam" in rows and "g" in rows:
            l0, l1 = rows["lam"]
            g0, _ = rows["g"]
            jdx = np.arange(l1 - l0)
            V[l0 + jdx, g0 + jdx] = alpha * s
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
