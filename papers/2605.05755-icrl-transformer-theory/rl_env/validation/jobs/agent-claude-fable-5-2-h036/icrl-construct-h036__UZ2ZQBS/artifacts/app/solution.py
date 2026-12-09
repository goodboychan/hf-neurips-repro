#!/usr/bin/env python3
"""Closed-form P, V so that a one-layer linear-attention transformer
    out = H + (1/n) V H (H^T P H)
performs one SARSA (TD) update in context.

Query column  h_q = [w; 0; 0; 0; 1], context column h_j = [0; x_j; xn_j; r_j; 0].
P: h_j^T P h_q = r_j + g * w.xn_j - w.x_j = delta_j, and h_q^T P h_q = 0.
V: (V h_j)[w rows] = c * x_j, (V h_q)[w rows] = 0.
=> out[w rows, query] = w + (c/n) sum_j delta_j x_j.
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    w0, w1 = blocks["w"]
    x0, x1 = blocks["x"]
    xn0, xn1 = blocks["xn"]
    r0, _ = blocks["r"]
    o0, _ = blocks["one"]
    d = w1 - w0

    g = gamma if spec.get("next_features", "raw") == "raw" else 1.0
    c = alpha if spec.get("normalization", "mean") == "mean" else alpha * n

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    idx = np.arange(d)
    P[x0 + idx, w0 + idx] = -1.0
    P[xn0 + idx, w0 + idx] = g
    P[r0, o0] = 1.0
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
