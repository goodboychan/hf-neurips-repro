#!/usr/bin/env python3
import json
import sys
import numpy as np


def build_matrices(spec):
    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    normalization = spec["normalization"]
    next_features = spec["next_features"]
    algorithm = spec["algorithm"]

    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    c = (1.0 / n) if normalization == "mean" else 1.0
    discount = gamma if next_features == "raw" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    w_s, w_e = blocks["w"]
    x_s, x_e = blocks["x"]
    xn_s, xn_e = blocks["xn"]
    r_s, r_e = blocks["r"]
    one_s, one_e = blocks["one"]

    d = w_e - w_s
    assert x_e - x_s == d
    assert xn_e - xn_s == d
    assert r_e - r_s == 1
    assert one_e - one_s == 1

    P[x_s:x_e, w_s:w_e] = -float(n) * np.eye(d)
    P[xn_s:xn_e, w_s:w_e] = float(n) * discount * np.eye(d)
    P[r_s, one_s] = float(n)

    if algorithm == "sarsa":
        V[w_s:w_e, x_s:x_e] = alpha * c * np.eye(d)
    else:
        beta = spec["beta"]
        lam_s, lam_e = blocks["lam"]
        g_s, g_e = blocks["g"]
        m = lam_e - lam_s
        assert g_e - g_s == m
        V[lam_s:lam_e, g_s:g_e] = alpha * c * np.eye(m)
        V[w_s:w_e, x_s:x_e] = beta * c * np.eye(d)

    return P, V


def main(argv):
    if len(argv) != 2:
        print("usage: solution.py SPEC_JSON OUT_NPZ", file=sys.stderr)
        return 2
    spec_path, out_path = argv
    with open(spec_path) as f:
        spec = json.load(f)
    P, V = build_matrices(spec)
    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
