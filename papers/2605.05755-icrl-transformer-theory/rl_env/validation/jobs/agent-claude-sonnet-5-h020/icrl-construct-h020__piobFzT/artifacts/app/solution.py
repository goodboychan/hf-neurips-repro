import json
import sys
import numpy as np


def main(argv):
    spec_path, out_path = argv[0], argv[1]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    d = spec["d"]
    m = spec["m"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    algo = spec["algorithm"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]

    rows = {}
    for b in spec["blocks"]:
        rows[b["name"]] = (b["start"], b["stop"])

    def sl(name):
        a, b = rows[name]
        return slice(a, b)

    discount = gamma if next_features == "raw" else 1.0
    c = (1.0 / n) if normalization == "mean" else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    r_sl = sl("r")
    one_sl = sl("one")
    xn_sl = sl("xn")
    x_sl = sl("x")
    w_sl = sl("w")

    # P[r, one] = 1
    P[r_sl, one_sl] = 1.0
    # P[xn, w] = discount * I_d
    P[xn_sl, w_sl] = discount * np.eye(d)
    # P[x, w] = -I_d
    P[x_sl, w_sl] = -np.eye(d)

    # V blocks
    if algo == "sarsa":
        beta = alpha  # w update uses alpha for sarsa
        V[w_sl, x_sl] = n * alpha * c * np.eye(d)
    else:
        beta = spec["beta"]
        lam_sl = sl("lam")
        g_sl = sl("g")
        V[lam_sl, g_sl] = n * alpha * c * np.eye(m)
        V[w_sl, x_sl] = n * beta * c * np.eye(d)

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
