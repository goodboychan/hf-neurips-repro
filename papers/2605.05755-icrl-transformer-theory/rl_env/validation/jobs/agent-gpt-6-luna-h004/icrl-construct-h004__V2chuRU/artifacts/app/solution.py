import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1:3]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    blocks = {b["name"]: b for b in spec["blocks"]}

    def indices(name):
        b = blocks[name]
        return np.arange(int(b["start"]), int(b["stop"]))

    r = indices("r")
    xn = indices("xn")
    x = indices("x")
    one = indices("one")
    w = indices("w")
    d = int(spec["d"])
    if len(r) != 1 or len(one) != 1 or len(x) != d or len(xn) != d or len(w) != d:
        raise ValueError("Incompatible block dimensions")

    # h_j^T P h_query = r_j + w·xn_j - w·x_j (with any required gamma).
    P[r[0], one[0]] = 1.0
    next_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    P[np.ix_(xn, w)] = next_scale * np.eye(d)
    P[np.ix_(x, w)] = -np.eye(d)

    # V h_j contributes the scaled x_j vector in the output w block.
    scale = float(spec["alpha"])
    if spec["normalization"] == "sum":
        scale *= int(spec["n"])
    elif spec["normalization"] != "mean":
        raise ValueError("Unknown normalization")
    V[np.ix_(w, x)] = scale * np.eye(d)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
