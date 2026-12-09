#!/usr/bin/env python3
"""Analytic P, V so that one linear-attention layer performs one SARSA (TD) update.

Layer: out = H + (1/n) * V H (H^T P H).  Query column q, context columns j:
  h_j^T P h_q = r_j * 1 + c * xn_j . w - x_j . w = delta_j   (0 for j = q)
  (V h_j) at rows w = scale * x_j ;  V h_q = 0 (x rows of the query are 0)
=> out[w, q] = w + (scale / n) * sum_j delta_j x_j
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    c = gamma if spec.get("next_features", "discounted") == "raw" else 1.0
    scale = alpha * n if spec.get("normalization", "mean") == "sum" else alpha

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    one = rows["one"][0]
    r = rows["r"][0]
    x0, x1 = rows["x"]
    n0, n1 = rows["xn"]
    w0, w1 = rows["w"]
    eye = np.eye(x1 - x0)

    P[r, one] = 1.0
    P[n0:n1, w0:w1] = c * eye
    P[x0:x1, w0:w1] = -eye
    V[w0:w1, x0:x1] = scale * eye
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
