#!/usr/bin/env python3
"""Build P, V so that one linear-attention layer performs one SARSA / actor-critic update.

Layer: out = H + (1/n) * V @ H @ (H.T @ P @ H)

P maps the query column (w, one) into the data rows so that h_j^T P h_q = delta_j:
    P[r, one]  = 1
    P[xn, w]   = discount * I   (gamma if next features are raw, else 1)
    P[x, w]    = -I
P @ h_j = 0 for context columns (their w and one rows are 0) and h_q^T P h_q = 0
(the query's r, x, xn rows are 0), so only the query column is changed.

V copies the data rows into the parameter rows with the step size:
    V[lam, g] = alpha * c * n * I
    V[w, x]   = step  * c * n * I   (step = beta for actor-critic, alpha for SARSA)
where c = 1/n for mean normalization and 1 for sum; the factor n cancels the layer's 1/n.
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    algo = spec["algorithm"]
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    discount = gamma if spec["next_features"] == "raw" else 1.0
    scale = 1.0 if spec["normalization"] == "mean" else float(n)

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    w0, w1 = rows["w"]
    x0, x1 = rows["x"]
    xn0, xn1 = rows["xn"]
    r0, _ = rows["r"]
    one0, _ = rows["one"]
    d = w1 - w0
    assert x1 - x0 == d and xn1 - xn0 == d
    idx = np.arange(d)

    P[r0, one0] = 1.0
    P[xn0 + idx, w0 + idx] = discount
    P[x0 + idx, w0 + idx] = -1.0

    if algo == "sarsa":
        V[w0 + idx, x0 + idx] = alpha * scale
    else:
        beta = float(spec["beta"])
        V[w0 + idx, x0 + idx] = beta * scale
        l0, l1 = rows["lam"]
        g0, g1 = rows["g"]
        m = l1 - l0
        assert g1 - g0 == m
        jdx = np.arange(m)
        V[l0 + jdx, g0 + jdx] = alpha * scale
    return P, V


def main(argv):
    if len(argv) != 3:
        sys.stderr.write("usage: solution.py SPEC_JSON OUT_NPZ\n")
        return 2
    with open(argv[1], "r") as f:
        spec = json.load(f)
    P, V = build(spec)
    with open(argv[2], "wb") as f:
        np.savez(f, P=P, V=V)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
