#!/usr/bin/env python3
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
    algorithm = str(spec.get("algorithm", "actor-critic")).lower()
    m = int(spec.get("m", 0) or 0)
    actor = (m > 0) and ("lam" in blocks) and ("g" in blocks) and blocks["lam"][1] > blocks["lam"][0]
    if "sarsa" in algorithm:
        actor = False

    next_features = str(spec.get("next_features", "raw")).lower()
    normalization = str(spec.get("normalization", "mean")).lower()
    g_next = gamma if next_features == "raw" else 1.0
    scale = 1.0 if normalization == "mean" else float(n)

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    one0, _ = blocks["one"]
    w0, w1 = blocks["w"]
    xn0, xn1 = blocks["xn"]
    x0, x1 = blocks["x"]
    r0, _ = blocks["r"]
    d = w1 - w0

    # h_j^T P h_q = r_j + g_next * w.xn_j - w.x_j = delta_j ; h_q^T P h_q = 0
    P[r0, one0] = 1.0
    for i in range(d):
        P[xn0 + i, w0 + i] = g_next
        P[x0 + i, w0 + i] = -1.0

    if actor:
        beta = float(spec.get("beta", alpha))
        l0, l1 = blocks["lam"]
        gg0, gg1 = blocks["g"]
        for i in range(min(l1 - l0, gg1 - gg0)):
            V[l0 + i, gg0 + i] = alpha * scale
        w_step = beta
    else:
        w_step = alpha
    for i in range(d):
        V[w0 + i, x0 + i] = w_step * scale

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
