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

    def sl(name):
        return slice(*blocks[name])

    # h_j^T P q = r_j + (gamma * xn_j - x_j)^T w.
    w0, w1 = blocks["w"]
    xn0, xn1 = blocks["xn"]
    x0, x1 = blocks["x"]
    if w1 - w0 != xn1 - xn0 or w1 - w0 != x1 - x0:
        raise ValueError("critic and feature block dimensions must match")
    discount = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    P[xn0:xn1, w0:w1] = discount * np.eye(w1 - w0)
    P[x0:x1, w0:w1] = -np.eye(w1 - w0)
    one0, one1 = blocks["one"]
    if one1 - one0 != 1:
        raise ValueError("one block must have width 1")
    r0, r1 = blocks["r"]
    if r1 - r0 != 1:
        raise ValueError("reward block must have width 1")
    P[r0, one0] = 1.0

    # The layer multiplies the context sum by 1/n. Compensate in V,
    # accounting for whether the requested update is a sum or a mean.
    norm_scale = int(spec["n"]) if spec["normalization"] == "sum" else 1.0
    alpha = float(spec["alpha"])
    lam0, lam1 = blocks["lam"]
    g0, g1 = blocks["g"]
    if lam1 - lam0 != g1 - g0:
        raise ValueError("actor parameter and score dimensions must match")
    V[lam0:lam1, g0:g1] = (norm_scale * alpha) * np.eye(lam1 - lam0)

    beta = float(spec["beta"])
    V[w0:w1, x0:x1] = (norm_scale * beta) * np.eye(w1 - w0)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
