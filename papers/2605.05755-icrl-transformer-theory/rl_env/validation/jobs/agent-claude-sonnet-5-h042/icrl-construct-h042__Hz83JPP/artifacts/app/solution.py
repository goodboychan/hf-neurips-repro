import sys, json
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
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    xn_s, xn_e = blocks["xn"]
    x_s, x_e = blocks["x"]
    w_s, w_e = blocks["w"]
    r_s, r_e = blocks["r"]
    one_s, one_e = blocks["one"]

    d = w_e - w_s
    assert xn_e - xn_s == d
    assert x_e - x_s == d

    discount = gamma if next_features == "raw" else 1.0
    c = (1.0 / n) if normalization == "mean" else 1.0

    I = np.eye(d)

    # S[j,n] = H[:,j]^T P H[:,n] = delta_j for context column j
    # delta_j = r_j + discount*(w . xn_j) - (w . x_j)
    P[xn_s:xn_e, w_s:w_e] = discount * I
    P[x_s:x_e, w_s:w_e] = -I
    P[r_s:r_e, one_s:one_e] = 1.0

    # (V@H)[w_rows, j] = n*alpha*c * x_j so that (1/n)*sum_j (VH)[w,j]*delta_j
    # = alpha*c*sum_j delta_j*x_j
    V[w_s:w_e, x_s:x_e] = n * alpha * c * I

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))


if __name__ == "__main__":
    main()
