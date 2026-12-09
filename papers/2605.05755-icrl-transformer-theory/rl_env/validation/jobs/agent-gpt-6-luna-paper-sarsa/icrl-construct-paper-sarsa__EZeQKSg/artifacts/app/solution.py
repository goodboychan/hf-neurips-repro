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
    alpha = float(spec["alpha"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def span(name):
        a, b = blocks[name]
        return slice(a, b)

    # Context-query score: r + w·xn - w·x.  If xn is raw,
    # its coefficient includes gamma; if already discounted, it does not.
    x = span("x")
    xn = span("xn")
    r = span("r")
    one = span("one")
    w = span("w")
    P[x, w] = -np.eye(d)
    next_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    P[xn, w] = next_scale * np.eye(d)
    P[r, one] = 1.0

    # Layer averages context values when normalization is mean. For sum,
    # compensate for the layer's fixed 1/n factor.
    value_scale = alpha if spec["normalization"] == "mean" else alpha * n
    V[w, x] = value_scale * np.eye(d)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
