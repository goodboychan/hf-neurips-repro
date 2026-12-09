import sys, json
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    gamma = float(spec["gamma"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    r0, r1 = blocks["r"]
    xn0, xn1 = blocks["xn"]
    x0, x1 = blocks["x"]
    w0, w1 = blocks["w"]
    o0, o1 = blocks["one"]
    d = w1 - w0

    g = gamma if spec.get("next_features", "raw") == "raw" else 1.0
    scale = alpha if spec.get("normalization", "mean") == "mean" else alpha * n

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    I = np.eye(d)
    # h_j^T P h_q = r_j + g * xn_j.w - x_j.w = delta_j
    P[r0, o0] = 1.0
    P[xn0:xn1, w0:w1] = g * I
    P[x0:x1, w0:w1] = -I
    # V maps x_j into the w rows, scaled by alpha
    V[w0:w1, x0:x1] = scale * I

    with open(out_path, "wb") as f:
        np.savez(f, P=P, V=V)


if __name__ == "__main__":
    main()
