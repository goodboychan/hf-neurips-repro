#!/usr/bin/env python3
"""Construct P and V so that the linear-attention layer computes one SARSA
(or actor-critic) parameter update in context, per the spec described in the
task (arXiv 2605.05755).

Usage: python3 solution.py SPEC_JSON OUT_NPZ
"""
import sys
import json
import numpy as np


def block_rows(spec):
    """{name: (start, stop)} for the blocks listed in the spec, in row order."""
    rows = {}
    for b in spec["blocks"]:
        rows[b["name"]] = (b["start"], b["stop"])
    return rows


def main(argv):
    spec_path, out_path = argv[0], argv[1]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    d = spec["d"]
    m = spec.get("m", 0)
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    algo = spec["algorithm"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]

    rows = block_rows(spec)
    ws, we = rows["w"]
    xs, xe = rows["x"]
    xns, xne = rows["xn"]
    rs, re = rows["r"]
    os_, oe = rows["one"]

    discount = gamma if next_features == "raw" else 1.0
    c = (1.0 / n) if normalization == "mean" else 1.0
    # The layer always divides by n internally (architecture-fixed), so we
    # need an effective alpha that, after the built-in /n, reproduces the
    # classical update's own alpha * c factor.
    eff_alpha = alpha * c * n

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    I_d = np.eye(d, dtype=np.float64)

    # P: bilinear form H_i^T P H_q for a context column i and the query column q
    # should equal eff_alpha * delta_i, where
    #   delta_i = r_i + discount * (w . xn_i) - w . x_i
    # H_i has nonzero blocks x_i, xn_i, r_i; H_q has nonzero blocks w, one (=1).
    P[xs:xe, ws:we] = -eff_alpha * I_d
    P[xns:xne, ws:we] = eff_alpha * discount * I_d
    P[rs:re, os_:oe] = eff_alpha  # scalar block, shape (1,1)

    # V: (V @ H)[:, i] in the w-rows should equal x_i for context columns i,
    # and 0 for the query column (since H's x-block of the query column is 0).
    V[ws:we, xs:xe] = I_d

    if algo == "actor-critic" and m > 0:
        beta = spec["beta"]
        lams, lame = rows["lam"]
        gs, ge = rows["g"]
        I_m = np.eye(m, dtype=np.float64)
        # Reuse the same P (same delta scaling via eff_alpha), but scale V's
        # lam-block differently so lam gets beta*c instead of alpha*c.
        k = beta / alpha if alpha != 0 else 0.0
        V[lams:lame, gs:ge] = k * I_m

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
