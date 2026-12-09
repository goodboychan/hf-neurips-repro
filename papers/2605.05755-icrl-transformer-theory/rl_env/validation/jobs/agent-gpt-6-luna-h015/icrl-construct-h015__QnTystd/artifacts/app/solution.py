import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    one_start, one_stop = blocks["one"]
    x_start, x_stop = blocks["x"]
    xn_start, xn_stop = blocks["xn"]
    w_start, w_stop = blocks["w"]
    r_start, r_stop = blocks["r"]
    d = min(x_stop - x_start, xn_stop - xn_start, w_stop - w_start)

    # h_j^T P h_query = r_j + (gamma if raw, else 1) w·xn_j - w·x_j.
    P[r_start, one_start] = 1.0
    next_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    for i in range(d):
        P[x_start + i, w_start + i] = -1.0
        P[xn_start + i, w_start + i] = next_scale

    # The layer contributes (1/n) V times the score-weighted context sum.
    # Choose this coefficient to implement the requested sum or mean update.
    route_scale = alpha * n if spec["normalization"] == "sum" else alpha
    for i in range(d):
        V[w_start + i, x_start + i] = route_scale

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
