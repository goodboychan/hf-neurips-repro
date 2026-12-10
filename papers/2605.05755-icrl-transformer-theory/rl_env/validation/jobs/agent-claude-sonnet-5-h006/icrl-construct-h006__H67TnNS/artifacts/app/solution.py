import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    d = spec["d"]
    m = spec["m"]
    algo = spec["algorithm"]
    alpha = spec["alpha"]
    beta = spec.get("beta", 0.0)
    gamma = spec["gamma"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]

    rows = {}
    for b in spec["blocks"]:
        rows[b["name"]] = (b["start"], b["stop"])

    discount = gamma if next_features == "raw" else 1.0
    c = (1.0 / n) if normalization == "mean" else 1.0
    norm_factor = c * n  # = 1 if mean, = n if sum

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    r_s, r_e = rows["r"]
    one_s, one_e = rows["one"]
    xn_s, xn_e = rows["xn"]
    w_s, w_e = rows["w"]
    x_s, x_e = rows["x"]

    # delta_j = r_j + discount*(w . xn_j) - (w . x_j), produced at h_j^T P h_q
    P[r_s:r_e, one_s:one_e] = 1.0
    P[xn_s:xn_e, w_s:w_e] = discount * np.eye(xn_e - xn_s)
    P[x_s:x_e, w_s:w_e] = -1.0 * np.eye(x_e - x_s)

    if algo == "sarsa":
        V[w_s:w_e, x_s:x_e] = alpha * norm_factor * np.eye(w_e - w_s)
    else:
        V[w_s:w_e, x_s:x_e] = beta * norm_factor * np.eye(w_e - w_s)
        lam_s, lam_e = rows["lam"]
        g_s, g_e = rows["g"]
        V[lam_s:lam_e, g_s:g_e] = alpha * norm_factor * np.eye(lam_e - lam_s)

    P = P.astype(np.float64)
    V = V.astype(np.float64)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
