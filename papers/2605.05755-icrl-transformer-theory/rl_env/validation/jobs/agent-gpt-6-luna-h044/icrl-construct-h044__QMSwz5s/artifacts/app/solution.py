import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    blocks = {b["name"]: slice(int(b["start"]), int(b["stop"]))
              for b in spec["blocks"]}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # The context-query score is the TD error:
    # r + (gamma or 1) * w·xn - w·x.
    x = blocks["x"]
    w = blocks["w"]
    r = blocks["r"]
    xn = blocks["xn"]
    one = blocks["one"]
    d = x.stop - x.start
    P[r.start, one.start] = 1.0
    P[x.start:x.stop, w.start:w.stop] = -np.eye(d)
    next_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
    P[xn.start:xn.stop, w.start:w.stop] = next_scale * np.eye(d)

    # The layer multiplies the context sum by 1/n. Compensate in V
    # so the resulting parameter increments have the specified sum/mean.
    norm = n if spec["normalization"] == "mean" else 1
    layer_compensation = n / norm
    beta = float(spec["beta"])
    V[w.start:w.stop, x.start:x.stop] = layer_compensation * beta * np.eye(d)

    if spec["algorithm"] == "actor-critic":
        g = blocks["g"]
        lam = blocks["lam"]
        m = g.stop - g.start
        alpha = float(spec["alpha"])
        V[lam.start:lam.stop, g.start:g.stop] = (
            layer_compensation * alpha * np.eye(m)
        )

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
