import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]

    rows = {}
    for block in spec["blocks"]:
        rows[block["name"]] = (block["start"], block["stop"])

    one_start, one_stop = rows["one"]
    one_row = one_start  # single row

    x_start, x_stop = rows["x"]
    xn_start, xn_stop = rows["xn"]
    r_start, r_stop = rows["r"]
    r_row = r_start
    w_start, w_stop = rows["w"]

    d = x_stop - x_start
    assert xn_stop - xn_start == d
    assert w_stop - w_start == d

    # discount multiplier applied to xn in the update:
    # if next_features == 'raw', xn holds raw next features and the update multiplies by gamma
    # if next_features == 'discounted', xn already includes gamma, update uses as-is (multiplier 1)
    discount = gamma if next_features == "raw" else 1.0

    # normalization constant c: mean -> 1/n, sum -> 1
    c = (1.0 / n) if normalization == "mean" else 1.0

    # k scales so that, combined with the layer's built-in (1/n) factor, we get alpha * c * sum_j delta_j x_j
    k = alpha * c * n

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # P: encode delta_j = r_j + discount*(w . xn_j) - (w . x_j) into (H^T P H)[j, n]
    P[r_row, one_row] = 1.0
    for i in range(d):
        P[x_start + i, w_start + i] = -1.0
        P[xn_start + i, w_start + i] = discount

    # V: route x_j (scaled by k) into the w rows of (V H)[:, j]
    for i in range(d):
        V[w_start + i, x_start + i] = k

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))


if __name__ == "__main__":
    main()
