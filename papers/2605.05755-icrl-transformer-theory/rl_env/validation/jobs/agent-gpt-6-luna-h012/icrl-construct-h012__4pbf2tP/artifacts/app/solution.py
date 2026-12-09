import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

    def rows(name):
        return slice(*blocks[name])

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # h_j^T P q = r_j + w·xn_j - w·x_j.
    next_scale = 1.0 if spec["next_features"] == "discounted" else float(spec["gamma"])
    w0, w1 = blocks["w"]
    x0, x1 = blocks["x"]
    xn0, xn1 = blocks["xn"]
    if w1 - w0 != x1 - x0 or w1 - w0 != xn1 - xn0:
        raise ValueError("critic and feature block dimensions must match")
    for k in range(w1 - w0):
        P[xn0 + k, w0 + k] = next_scale
        P[x0 + k, w0 + k] = -1.0
    r0, r1 = blocks["r"]
    one0, one1 = blocks["one"]
    if r1 - r0 != 1 or one1 - one0 != 1:
        raise ValueError("reward and constant blocks must be scalar")
    P[r0, one0] = 1.0

    # The layer contributes (1/n) V h_j δ_j. Choose these coefficients
    # to match the requested sum or mean update convention.
    norm_scale = n if spec["normalization"] == "sum" else 1.0
    V[rows("lam"), rows("g")] = float(spec["alpha"]) * norm_scale * np.eye(blocks["lam"][1] - blocks["lam"][0], blocks["g"][1] - blocks["g"][0])
    V[rows("w"), rows("x")] = float(spec["beta"]) * norm_scale * np.eye(w1 - w0, x1 - x0)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
