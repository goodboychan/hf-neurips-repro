#!/usr/bin/env python3
"""Build P and V so that one linear-attention layer

    out = H + (1/n) * V @ H @ (H.T @ P @ H)

carries out one SARSA / actor-critic update exactly.

For the query column q: out[:, q] = h_q + (1/n) * V * sum_k h_k * (h_k^T P h_q).
P is chosen so that h_k^T P h_q = delta_k = r_k + w.xn_k - w.x_k for the context
columns k (and 0 for k = q, since the query column is zero in the rows r, x, xn).
V then copies g_k into the lam rows and x_k into the w rows with the step sizes.
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

    def idx(name):
        s, e = rows[name]
        return np.arange(s, e)

    gamma = float(spec.get("gamma", 1.0))
    gfac = gamma if spec.get("next_features", "discounted") == "raw" else 1.0
    scale = float(n) if spec.get("normalization", "mean") == "sum" else 1.0
    alpha = float(spec.get("alpha", 0.0))

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x, xn, w = idx("x"), idx("xn"), idx("w")
    r, one = idx("r"), idx("one")

    # h_k^T P h_q = r_k * 1 + gfac * xn_k . w - x_k . w
    P[r[0], one[0]] = 1.0
    P[xn, w] = gfac
    P[x, w] = -1.0

    if spec.get("algorithm", "actor-critic") == "sarsa":
        V[w, x] = alpha * scale
    else:
        beta = float(spec["beta"])
        lam, g = idx("lam"), idx("g")
        V[lam, g] = alpha * scale
        V[w, x] = beta * scale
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
