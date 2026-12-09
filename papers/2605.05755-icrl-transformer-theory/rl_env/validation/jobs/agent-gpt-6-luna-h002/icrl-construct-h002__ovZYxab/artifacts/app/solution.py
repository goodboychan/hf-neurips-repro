import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def span(name):
        return blocks[name]

    # The context-to-query bilinear score is the TD error.
    r0, r1 = span("r")
    one0, one1 = span("one")
    P[r0, one0] = 1.0

    x0, x1 = span("x")
    xn0, xn1 = span("xn")
    w0, w1 = span("w")
    if x1 - x0 != w1 - w0 or xn1 - xn0 != w1 - w0:
        raise ValueError("feature and critic parameter dimensions do not match")
    gamma = float(spec["gamma"])
    if spec.get("next_features") == "discounted":
        gamma = 1.0
    for i in range(w1 - w0):
        P[x0 + i, w0 + i] = -1.0
        P[xn0 + i, w0 + i] = gamma

    # Map context score features into their corresponding output parameter blocks.
    lam0, lam1 = span("lam")
    g0, g1 = span("g")
    if lam1 - lam0 != g1 - g0:
        raise ValueError("actor parameter and score dimensions do not match")
    alpha = float(spec["alpha"])
    for i in range(lam1 - lam0):
        V[lam0 + i, g0 + i] = alpha

    beta = float(spec.get("beta", 0.0))
    for i in range(w1 - w0):
        V[w0 + i, x0 + i] = beta

    # P and V contain the update coefficients; the layer itself supplies 1/n.
    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
