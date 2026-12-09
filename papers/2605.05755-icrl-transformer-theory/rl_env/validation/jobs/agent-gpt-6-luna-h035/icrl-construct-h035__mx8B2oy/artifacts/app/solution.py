import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    alpha = float(spec["alpha"])
    n = int(spec["n"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"]))
              for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    if spec["algorithm"] != "sarsa":
        raise ValueError("This solution implements SARSA")

    r0, r1 = blocks["r"]
    xn0, xn1 = blocks["xn"]
    x0, x1 = blocks["x"]
    w0, w1 = blocks["w"]
    one0, one1 = blocks["one"]
    d = int(spec["d"])
    if (r1 - r0 != 1 or xn1 - xn0 != d or x1 - x0 != d
            or w1 - w0 != d or one1 - one0 != 1):
        raise ValueError("Inconsistent block dimensions")

    # Context score: r + gamma * w·xn - w·x. If xn already
    # contains discounted features, its coefficient is one instead.
    next_scale = (float(spec["gamma"])
                  if spec["next_features"] == "raw" else 1.0)
    P[r0, one0] = 1.0
    P[xn0:xn1, w0:w1] = next_scale * np.eye(d)
    P[x0:x1, w0:w1] = -np.eye(d)

    # The layer has an intrinsic 1/n factor. For sum normalization,
    # compensate for it; for mean normalization, use alpha directly.
    normalization_scale = n if spec["normalization"] == "sum" else 1.0
    V[w0:w1, x0:x1] = (alpha * normalization_scale) * np.eye(d)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
