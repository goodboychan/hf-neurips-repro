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
    gamma = float(spec["gamma"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"]))
              for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    xn0, xn1 = blocks["xn"]
    w0, w1 = blocks["w"]
    r0, r1 = blocks["r"]
    one0, one1 = blocks["one"]
    x0, x1 = blocks["x"]

    # Context-column score: r_j + gamma * w·xn_j - w·x_j.
    next_scale = gamma if spec["next_features"] == "raw" else 1.0
    P[xn0:xn1, w0:w1] = next_scale * np.eye(xn1 - xn0, w1 - w0)
    P[x0:x1, w0:w1] = -np.eye(x1 - x0, w1 - w0)
    P[r0:r1, one0:one1] = 1.0

    # The layer applies 1/n outside V. Choose V so its contribution is
    # alpha * sum_j(delta_j*x_j) for sum normalization, or alpha/n times
    # that sum for mean normalization.
    update_scale = alpha * n if spec["normalization"] == "sum" else alpha
    V[w0:w1, x0:x1] = update_scale * np.eye(w1 - w0, x1 - x0)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
