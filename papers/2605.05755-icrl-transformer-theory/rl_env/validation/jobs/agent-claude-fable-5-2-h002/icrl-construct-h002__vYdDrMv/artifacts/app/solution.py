#!/usr/bin/env python3
"""Closed-form P, V for a one-layer linear-attention transformer implementing one
SARSA / actor-critic update in context.

    out = H + (1/n) V H (H^T P H)

Query column: out_q = h_q + (1/n) sum_j (V h_j) (h_j^T P h_q).
P is chosen so that h_j^T P h_q = delta_j = r_j + disc * w.xn_j - w.x_j for context columns j,
V so that V h_j = n*c*(alpha g_j -> lam rows, beta x_j -> w rows).  V h_q = 0, so the j = query term vanishes.
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec["D"])
    n = int(spec["n"])
    rows = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    algo = spec.get("algorithm", "actor-critic")
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    disc = gamma if spec.get("next_features", "raw") == "raw" else 1.0
    c = 1.0 / n if spec.get("normalization", "mean") == "mean" else 1.0
    scale = c * n  # the layer itself divides by n

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    xs, xe = rows["x"]
    ns, ne = rows["xn"]
    ws, we = rows["w"]
    rs, _ = rows["r"]
    os_, _ = rows["one"]
    d = we - ws

    # h_j^T P h_q = r_j * 1 + disc * xn_j . w - x_j . w
    P[rs, os_] = 1.0
    idx = np.arange(d)
    P[ns + idx, ws + idx] = disc
    P[xs + idx, ws + idx] = -1.0

    if algo == "sarsa":
        V[ws + idx, xs + idx] = alpha * scale
    else:
        beta = float(spec.get("beta", alpha))
        V[ws + idx, xs + idx] = beta * scale
        ls, le = rows["lam"]
        gs, ge = rows["g"]
        m = le - ls
        midx = np.arange(m)
        V[ls + midx, gs + midx] = alpha * scale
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
