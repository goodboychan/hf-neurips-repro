import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec["alpha"])
    gamma = float(spec.get("gamma", 1.0))
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    xs, xe = blocks["x"]
    ns, ne = blocks["xn"]
    rs, re_ = blocks["r"]
    os_, oe = blocks["one"]
    ws, we = blocks["w"]
    d = xe - xs

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # h_j^T P h_q = r_j + g * w.xn_j - w.x_j = delta_j
    g = gamma if spec.get("next_features", "discounted") == "raw" else 1.0
    idx = np.arange(d)
    P[xs + idx, ws + idx] = -1.0
    P[ns + idx, ws + idx] = g
    P[rs, os_] = 1.0

    # V h_j puts scale * x_j into the w rows
    scale = alpha
    if spec.get("normalization", "mean") == "sum":
        scale = alpha * n  # layer divides by n; cancel it
    V[ws + idx, xs + idx] = scale

    with open(out_path, "wb") as f:
        np.savez(f, P=P, V=V)


if __name__ == "__main__":
    main()
