import sys
import json
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    algorithm = spec["algorithm"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]

    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x_s, x_e = blocks["x"]
    xn_s, xn_e = blocks["xn"]
    r_s, r_e = blocks["r"]
    one_s, one_e = blocks["one"]
    w_s, w_e = blocks["w"]

    d = x_e - x_s

    # discount applied to xn inside the bilinear form: if xn already carries
    # gamma (discounted), the form just uses coefficient 1; if raw, multiply
    # by gamma here.
    discount = gamma if next_features == "raw" else 1.0

    # P encodes delta_j = r_j + discount*(w . xn_j) - w . x_j as the bilinear
    # form H[:,j]^T P H[:,n], using the constant 'one' row of the query column
    # as a bias enabler for r_j (since r_j itself is not multiplied by
    # anything from the query column in the classical update).
    P[r_s:r_e, one_s:one_e] = 1.0
    P[x_s:x_e, w_s:w_e] = -np.eye(d)
    P[xn_s:xn_e, w_s:w_e] = discount * np.eye(d)

    # forward() always divides by n once; to get an overall factor of 1/n
    # (mean) we need no extra scaling, to get an overall factor of 1 (sum)
    # we must scale V by n to cancel the layer's inherent 1/n.
    scale = 1.0 if normalization == "mean" else float(n)

    if algorithm == "actor-critic":
        beta = spec["beta"]
        lam_s, lam_e = blocks["lam"]
        g_s, g_e = blocks["g"]
        m = lam_e - lam_s
        V[lam_s:lam_e, g_s:g_e] = alpha * scale * np.eye(m)
        V[w_s:w_e, x_s:x_e] = beta * scale * np.eye(d)
    else:
        V[w_s:w_e, x_s:x_e] = alpha * scale * np.eye(d)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
