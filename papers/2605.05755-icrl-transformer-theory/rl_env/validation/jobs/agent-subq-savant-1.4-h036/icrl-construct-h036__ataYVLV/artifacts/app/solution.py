import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    d = int(spec["d"])
    n = int(spec["n"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    if spec["algorithm"] != "sarsa":
        raise ValueError("this solution handles the SARSA spec")

    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    g = gamma if spec["next_features"] == "raw" else 1.0
    # The layer always contains a factor 1/n; for mean normalization we
    # want alpha/n, and for sum normalization we want alpha.
    s = alpha * (n if spec["normalization"] == "sum" else 1.0)

    xs, xe = blocks["x"]
    ns, ne = blocks["xn"]
    rs, re = blocks["r"]
    os, oe = blocks["one"]
    ws, we = blocks["w"]

    # (H^T P H)[j, query] = s * (r_j + g*w.xn_j - w.x_j)
    P[xs:xe, ws:we] = -s * np.eye(d)
    P[ns:ne, ws:we] = s * g * np.eye(d)
    P[rs:re, os:oe] = s

    # (V H)[w rows, j] = x_j, so the query column update lands in w rows.
    V[ws:we, xs:xe] = np.eye(d)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
