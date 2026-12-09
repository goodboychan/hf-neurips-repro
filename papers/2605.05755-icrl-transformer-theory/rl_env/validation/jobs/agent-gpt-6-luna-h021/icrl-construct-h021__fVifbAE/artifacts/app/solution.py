import json
import sys
import numpy as np

spec_path, out_path = sys.argv[1], sys.argv[2]
with open(spec_path, "r", encoding="utf-8") as f:
    spec = json.load(f)

D = int(spec["D"])
n = int(spec["n"])
alpha = float(spec["alpha"])
blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

def block(name):
    return blocks[name]

xs, xe = block("x")
rs, re = block("r")
xns, xne = block("xn")
ws, we = block("w")
ones, onee = block("one")
d = xe - xs
assert re - rs == 1 and xne - xns == d and we - ws == d and onee - ones == 1

# P makes h_j^T P h_query equal the SARSA TD error for transition j.
P = np.zeros((D, D), dtype=np.float64)
P[rs, ones] = 1.0
P[xs:xe, ws:we] = -np.eye(d)
gamma = float(spec["gamma"])
next_scale = gamma if spec.get("next_features", "raw") == "raw" else 1.0
P[xns:xne, ws:we] = next_scale * np.eye(d)

# V maps the context x value into the output w rows. The layer itself
# divides by n, so compensate according to the requested normalization.
normalization = spec.get("normalization", "mean")
if normalization == "sum":
    value_scale = alpha * n
elif normalization == "mean":
    value_scale = alpha
else:
    raise ValueError("unsupported normalization: " + str(normalization))
V = np.zeros((D, D), dtype=np.float64)
V[ws:we, xs:xe] = value_scale * np.eye(d)

np.savez(out_path, P=P, V=V)
