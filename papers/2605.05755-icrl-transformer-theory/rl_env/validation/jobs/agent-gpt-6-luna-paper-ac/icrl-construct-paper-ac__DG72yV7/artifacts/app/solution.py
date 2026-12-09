import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1:3]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    blocks = {b["name"]: slice(int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x = blocks["x"]
    xn = blocks["xn"]
    r = blocks["r"]
    g = blocks["g"]
    lam = blocks["lam"]
    w = blocks["w"]
    d = x.stop - x.start
    if xn.stop - xn.start != d or w.stop - w.start != d:
        raise ValueError("x, xn, and w dimensions must agree")
    if g.stop - g.start != lam.stop - lam.start:
        raise ValueError("g and lam dimensions must agree")
    if r.stop - r.start != 1:
        raise ValueError("reward block must have one row")

    # H_j^T P H_query = r_j + w·xn_j - w·x_j (with gamma
    # applied here only when the next-feature block is raw).
    P[x, w] = -np.eye(d)
    xn_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    P[xn, w] = xn_scale * np.eye(d)
    P[r, blocks["one"]] = 1.0

    # The layer applies an overall 1/n. Compensate for it when the
    # requested update uses an unnormalized sum.
    norm_scale = 1.0 if spec["normalization"] == "mean" else float(n)
    V[lam, g] = (float(spec["alpha"]) * norm_scale) * np.eye(lam.stop - lam.start)
    V[w, x] = (float(spec["beta"]) * norm_scale) * np.eye(d)

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
