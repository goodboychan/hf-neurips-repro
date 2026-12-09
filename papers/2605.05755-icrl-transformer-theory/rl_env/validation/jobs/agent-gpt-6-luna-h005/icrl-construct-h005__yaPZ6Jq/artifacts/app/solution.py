import json
import sys
import numpy as np

spec_path, out_path = sys.argv[1], sys.argv[2]
with open(spec_path, "r", encoding="utf-8") as f:
    spec = json.load(f)

D = int(spec["D"])
blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

def idx(name):
    start, stop = blocks[name]
    return range(start, stop)

one = next(iter(idx("one")))
lam = list(idx("lam"))
w = list(idx("w"))
xn = list(idx("xn"))
x = list(idx("x"))
g = list(idx("g"))
r = next(iter(idx("r")))

# H[:, j]^T P H[:, query] = r_j + gamma*w·xn_j - w·x_j
P[r, one] = 1.0
next_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
for i in range(int(spec["d"])):
    P[xn[i], w[i]] = next_scale
    P[x[i], w[i]] = -1.0

# V maps each context column to the desired parameter-update directions.
normalization_scale = 1.0 if spec["normalization"] == "mean" else float(spec["n"])
for i in range(int(spec["m"])):
    V[lam[i], g[i]] = float(spec["alpha"]) * normalization_scale
for i in range(int(spec["d"])):
    V[w[i], x[i]] = float(spec["beta"]) * normalization_scale

np.savez(out_path, P=P, V=V)
