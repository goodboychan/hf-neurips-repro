import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    algo = spec["algorithm"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    beta = spec.get("beta")

    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    c = 1.0 / n if spec["normalization"] == "mean" else 1.0
    discount = gamma if spec["next_features"] == "raw" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    one_s, one_e = blocks["one"]
    w_s, w_e = blocks["w"]
    x_s, x_e = blocks["x"]
    xn_s, xn_e = blocks["xn"]
    r_s, r_e = blocks["r"]

    d = w_e - w_s
    assert (xn_e - xn_s) == d
    assert (x_e - x_s) == d

    # P maps h_j (context column j) and h_n (query column) so that
    # h_j^T P h_n = delta_j = r_j + discount*(w . xn_j) - w . x_j
    P[r_s:r_e, one_s:one_e] = 1.0
    P[xn_s:xn_e, w_s:w_e] = discount * np.eye(d)
    P[x_s:x_e, w_s:w_e] = -1.0 * np.eye(d)

    # V routes delta_j (weighted sum over context columns via H @ scores)
    # into the lam and w rows of the query column, with the right
    # coefficients so that after the layer's built-in division by n,
    # the result matches alpha/beta times the (mean or sum) normalized
    # sum of delta_j * g_j (lam) or delta_j * x_j (w).
    if algo == "sarsa":
        coeff_w = alpha * c * n
        V[w_s:w_e, x_s:x_e] = coeff_w * np.eye(d)
    else:
        coeff_w = beta * c * n
        V[w_s:w_e, x_s:x_e] = coeff_w * np.eye(d)

        lam_s, lam_e = blocks["lam"]
        g_s, g_e = blocks["g"]
        m = lam_e - lam_s
        assert (g_e - g_s) == m

        coeff_lam = alpha * c * n
        V[lam_s:lam_e, g_s:g_e] = coeff_lam * np.eye(m)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
