"""Baseline paper_layout (the oracle with one change): the paper's P*, V* (arXiv 2605.05755, Eq. 5 and Eq. 15) placed at the stated rows.

    python3 solution.py SPEC_JSON OUT_NPZ      (this file is shipped as solution/solution.py of each Harbor task)

In the attention score of context column j against the query column, h_j' P q, the entries
P[x, w] = -1, P[xn, w] = c (c = gamma for raw next features, 1 for discounted ones) and P[r, one] = 1 give
-w.x_j + c w.xn_j + r_j = delta_j. V then copies k * x_j into the w rows (k = alpha for SARSA, beta for
actor-critic) and k * g_j into the lam rows (k = alpha), times n for "sum" normalization, because the layer
divides by n. Everything else is 0 (unused rows such as aux included).
"""

import json
import sys

import numpy as np


def construct(spec):
    order = ["x", "xn", "r", "g", "one", "lam", "w"] if spec["algorithm"] != "sarsa" else ["x", "xn", "r", "one", "w"]
    size = {"x": spec["d"], "xn": spec["d"], "r": 1, "g": spec["m"], "one": 1, "lam": spec["m"], "w": spec["d"]}
    rows, at = {}, 0
    for b in order:  # baseline: the paper's layout, padded with zero rows to D
        rows[b] = (at, at + size[b])
        at += size[b]
    D, n = spec["D"], spec["n"]
    P = np.zeros((D, D))
    V = np.zeros((D, D))
    discount, c = 1.0, 1.0  # baseline: the paper's rule

    def eye(M, out_block, in_block, value):
        (a, b), (e, f) = rows[out_block], rows[in_block]
        M[a:b, e:f] = value * np.eye(b - a)

    eye(P, "x", "w", -1.0)
    eye(P, "xn", "w", discount)
    P[rows["r"][0], rows["one"][0]] = 1.0
    if spec["algorithm"] == "sarsa":
        eye(V, "w", "x", spec["alpha"] * c)
    else:
        eye(V, "w", "x", spec["beta"] * c)
        eye(V, "lam", "g", spec["alpha"] * c)
    return P, V


def main():
    with open(sys.argv[1]) as f:
        spec = json.load(f)
    P, V = construct(spec)
    np.savez(sys.argv[2], P=P, V=V)


if __name__ == "__main__":
    main()
