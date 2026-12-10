import sys, json
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    d = spec["d"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]

    rows = {}
    for block in spec["blocks"]:
        rows[block["name"]] = (block["start"], block["stop"])

    x0, x1 = rows["x"]
    r0, r1 = rows["r"]
    xn0, xn1 = rows["xn"]
    w0, w1 = rows["w"]
    one0, one1 = rows["one"]

    assert x1 - x0 == d
    assert xn1 - xn0 == d
    assert w1 - w0 == d
    assert r1 - r0 == 1
    assert one1 - one0 == 1

    discount = gamma if next_features == "raw" else 1.0
    c = (1.0 / n) if normalization == "mean" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    I_d = np.eye(d, dtype=np.float64)

    # P[x_rows, w_cols] = -I_d
    P[x0:x1, w0:w1] = -I_d
    # P[xn_rows, w_cols] = discount * I_d
    P[xn0:xn1, w0:w1] = discount * I_d
    # P[r_row, one_col] = 1
    P[r0:r1, one0:one1] = 1.0

    # V[w_rows, x_cols] = alpha * c * n * I_d
    V[w0:w1, x0:x1] = alpha * c * n * I_d

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
