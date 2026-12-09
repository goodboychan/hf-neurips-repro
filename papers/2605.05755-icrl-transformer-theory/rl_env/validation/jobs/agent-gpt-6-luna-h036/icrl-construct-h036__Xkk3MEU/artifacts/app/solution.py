import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    d = int(spec["d"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def block(name):
        return blocks[name]

    w0, w1 = block("w")
    x0, x1 = block("x")
    xn0, xn1 = block("xn")
    r0, r1 = block("r")
    one0, one1 = block("one")
    if w1 - w0 != d or x1 - x0 != d or xn1 - xn0 != d or r1 - r0 != 1 or one1 - one0 != 1:
        raise ValueError("Unexpected SARSA block dimensions")

    # Context-column score: r + gamma*w·xn - w·x.
    P[x0:x1, w0:w1] = -np.eye(d)
    gamma = float(spec["gamma"])
    if spec["next_features"] == "raw":
        P[xn0:xn1, w0:w1] = gamma * np.eye(d)
    elif spec["next_features"] == "discounted":
        P[xn0:xn1, w0:w1] = np.eye(d)
    else:
        raise ValueError("Unknown next_features convention")
    P[r0, one0] = 1.0

    # Map each context score-weighted x into the parameter output.
    scale = float(spec["alpha"])
    if spec["normalization"] == "sum":
        scale *= n  # The layer itself always divides by n.
    elif spec["normalization"] != "mean":
        raise ValueError("Unknown normalization")
    V[w0:w1, x0:x1] = scale * np.eye(d)

    # All remaining entries are zero, in particular V on query-supported columns.
    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
