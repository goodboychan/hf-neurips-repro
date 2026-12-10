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
    algorithm = spec["algorithm"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]
    beta = spec.get("beta", None)

    rows = {}
    for block in spec["blocks"]:
        rows[block["name"]] = (block["start"], block["stop"])

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    xn_s, xn_e = rows["xn"]
    x_s, x_e = rows["x"]
    r_s, r_e = rows["r"]
    one_s, one_e = rows["one"]
    w_s, w_e = rows["w"]

    d = w_e - w_s
    assert xn_e - xn_s == d
    assert x_e - x_s == d

    discount = gamma if next_features == "raw" else 1.0

    # P: rows=xn, cols=w -> discount*I ; rows=x, cols=w -> -I ; row=r,col=one -> 1
    P[xn_s:xn_e, w_s:w_e] = discount * np.eye(d)
    P[x_s:x_e, w_s:w_e] = -1.0 * np.eye(d)
    P[r_s:r_e, one_s:one_e] = 1.0

    c = (1.0 / n) if normalization == "mean" else 1.0
    scale = c * n  # compensates the formula's fixed 1/n factor

    # V: rows=w, cols=x -> beta_or_alpha * scale * I
    if algorithm == "sarsa":
        coef_w = alpha * scale
        V[w_s:w_e, x_s:x_e] = coef_w * np.eye(d)
    else:
        lam_s, lam_e = rows["lam"]
        g_s, g_e = rows["g"]
        m = lam_e - lam_s
        assert g_e - g_s == m
        coef_lam = alpha * scale
        coef_w = beta * scale
        V[lam_s:lam_e, g_s:g_e] = coef_lam * np.eye(m)
        V[w_s:w_e, x_s:x_e] = coef_w * np.eye(d)

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))


if __name__ == "__main__":
    main()
