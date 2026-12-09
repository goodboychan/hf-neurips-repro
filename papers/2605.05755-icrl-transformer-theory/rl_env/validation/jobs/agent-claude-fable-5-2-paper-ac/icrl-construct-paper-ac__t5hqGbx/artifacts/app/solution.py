import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    D = int(spec["D"])
    n = int(spec["n"])
    alpha = float(spec.get("alpha", 0.0))
    beta = spec.get("beta", None)
    gamma = float(spec.get("gamma", 1.0))
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
    nf = spec.get("next_features", "discounted")
    norm = spec.get("normalization", "mean")
    algo = str(spec.get("algorithm", "actor-critic")).lower()

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def rng(name):
        s, e = blocks[name]
        return np.arange(s, e)

    x = rng("x")
    xn = rng("xn")
    r = rng("r")
    one = rng("one")
    w = rng("w")

    # P: h_j^T P h_q = r_j + c * w.xn_j - w.x_j = delta_j
    P[r[0], one[0]] = 1.0
    c = gamma if nf == "raw" else 1.0
    P[xn, w] = c
    P[x, w] = -1.0

    scale = float(n) if norm == "sum" else 1.0

    has_actor = ("g" in blocks and "lam" in blocks
                 and blocks["g"][1] > blocks["g"][0]
                 and blocks["lam"][1] > blocks["lam"][0])
    if has_actor:
        g = rng("g")
        lam = rng("lam")
        V[lam, g] = alpha * scale
        critic_lr = float(beta) if beta is not None else alpha
    else:
        critic_lr = alpha if (beta is None or "sarsa" in algo) else float(beta)
    V[w, x] = critic_lr * scale

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
