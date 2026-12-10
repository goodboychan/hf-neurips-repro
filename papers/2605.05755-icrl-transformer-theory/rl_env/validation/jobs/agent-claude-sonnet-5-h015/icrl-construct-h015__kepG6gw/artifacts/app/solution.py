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
    next_features = spec["next_features"]
    normalization = spec["normalization"]

    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}
    one_start, _ = blocks["one"]
    x_start, x_stop = blocks["x"]
    xn_start, xn_stop = blocks["xn"]
    w_start, w_stop = blocks["w"]
    r_start, _ = blocks["r"]
    d = x_stop - x_start

    # g: the multiplier applied to w . xn_j inside delta_j.
    # If xn already holds gamma * next_features ("discounted"), the update uses it as-is (g = 1).
    # If xn holds raw next features ("raw"), the update multiplies by gamma (g = gamma).
    g = gamma if next_features == "raw" else 1.0

    # c: normalization constant applied to the summed update.
    c = (1.0 / n) if normalization == "mean" else 1.0

    # scale chosen so that, after the layer's own 1/n factor, the output matches
    # w + alpha * c * sum_j delta_j * x_j exactly.
    scale = n * alpha * c

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # Constant term of delta_j (r_j) routed through the 'one' column of the query.
    P[r_start, one_start] = scale

    # Linear-in-w terms of delta_j: -x_j[k] and +g*xn_j[k], routed through the 'w' column of the query.
    for k in range(d):
        P[x_start + k, w_start + k] = -scale
        P[xn_start + k, w_start + k] = scale * g
        V[w_start + k, x_start + k] = 1.0

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
