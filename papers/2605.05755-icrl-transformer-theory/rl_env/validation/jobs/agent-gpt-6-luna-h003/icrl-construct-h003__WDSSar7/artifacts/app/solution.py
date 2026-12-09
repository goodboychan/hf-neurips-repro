import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"]))
              for b in spec["blocks"]}
    one0, one1 = blocks["one"]
    x0, x1 = blocks["x"]
    xn0, xn1 = blocks["xn"]
    r0, r1 = blocks["r"]
    w0, w1 = blocks["w"]

    d = x1 - x0
    if xn1 - xn0 != d or w1 - w0 != d or r1 - r0 != 1 or one1 - one0 != 1:
        raise ValueError("Incompatible block dimensions")

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # h_j^T P h_query = r_j + w·xn_j - w·x_j.
    P[r0, one0] = 1.0
    next_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    for i in range(d):
        P[xn0 + i, w0 + i] = next_scale
        P[x0 + i, w0 + i] = -1.0

    # The layer contributes (1/n) V sum_j h_j score_j.
    # Map x features to w; set the scale for mean or sum normalization.
    alpha = float(spec["alpha"])
    normalization = spec["normalization"]
    if normalization == "mean":
        scale = alpha
    elif normalization == "sum":
        scale = alpha / int(spec["n"])
    else:
        raise ValueError("Unknown normalization")
    for i in range(d):
        V[w0 + i, x0 + i] = scale

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
