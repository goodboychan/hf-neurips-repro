import json
import sys
import numpy as np

spec_path, out_path = sys.argv[1], sys.argv[2]
with open(spec_path, "r", encoding="utf-8") as f:
    spec = json.load(f)

D = int(spec["D"])
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)
blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}
def bounds(name):
    return blocks[name]

r0, r1 = bounds("r")
one0, one1 = bounds("one")
w0, w1 = bounds("w")
xn0, xn1 = bounds("xn")
x0, x1 = bounds("x")

# Attention score h_j^T P q = r_j + w·xn_j - w·x_j.
P[r0, one0] = 1.0
feature_count = w1 - w0
if xn1 - xn0 != feature_count or x1 - x0 != feature_count:
    raise ValueError("feature block dimensions must match the parameter block")
xn_scale = float(spec["gamma"]) if spec["next_features"] == "raw" else 1.0
P[xn0:xn1, w0:w1] = xn_scale * np.eye(feature_count)
P[x0:x1, w0:w1] = -np.eye(feature_count)

# The layer contributes (1/n) V sum_j h_j score_j. Select x_j into w rows.
# For sum normalization the desired update coefficient per transition is alpha;
# for mean normalization it is alpha/n.
per_transition = float(spec["alpha"])
if spec["normalization"] == "mean":
    per_transition /= int(spec["n"])
elif spec["normalization"] != "sum":
    raise ValueError("unknown normalization")
V[w0:w1, x0:x1] = (int(spec["n"]) * per_transition) * np.eye(feature_count)

np.savez(out_path, P=P, V=V)
