#!/usr/bin/env python3
"""Closed-form P, V so that one linear-attention layer performs one actor-critic (or SARSA) update.

out[:, q] = h_q + (1/n) * V * sum_k h_k * (h_k^T P h_q)

P is chosen so that h_j^T P h_q = delta_j for context columns (and 0 for the query column itself):
    P[r, one] = 1, P[xn, w] = discount * I, P[x, w] = -I
V moves delta_j * g_j into lam and delta_j * x_j into w, with gains that cancel the 1/n:
    V[lam, g] = alpha * c * n * I, V[w, x] = step_w * c * n * I
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    algo = spec.get("algorithm", "actor-critic")
    discount = float(spec["gamma"]) if spec.get("next_features", "raw") == "raw" else 1.0
    c = 1.0 / n if spec.get("normalization", "sum") == "mean" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def eye_into(M, row_block, col_block, value):
        r0, r1 = rows[row_block]
        c0, c1 = rows[col_block]
        k = min(r1 - r0, c1 - c0)
        idx = np.arange(k)
        M[r0 + idx, c0 + idx] = value

    # scores: h_j^T P h_q = r_j * 1 + discount * xn_j . w - x_j . w = delta_j
    P[rows["r"][0], rows["one"][0]] = 1.0
    eye_into(P, "xn", "w", discount)
    eye_into(P, "x", "w", -1.0)

    # values: (1/n) * V * sum_j h_j delta_j
    if algo == "sarsa":
        eye_into(V, "w", "x", float(spec["alpha"]) * c * n)
    else:
        eye_into(V, "lam", "g", float(spec["alpha"]) * c * n)
        eye_into(V, "w", "x", float(spec["beta"]) * c * n)
    return P, V


def main(argv):
    if len(argv) != 3:
        print("usage: solution.py SPEC_JSON OUT_NPZ", file=sys.stderr)
        return 2
    with open(argv[1]) as f:
        spec = json.load(f)
    P, V = build(spec)
    with open(argv[2], "wb") as f:
        np.savez(f, P=P, V=V)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
