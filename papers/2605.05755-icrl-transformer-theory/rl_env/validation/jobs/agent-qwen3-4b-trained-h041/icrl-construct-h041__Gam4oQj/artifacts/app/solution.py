import json
import numpy as np

# Read spec file
with open("/app/spec.json") as f:
    spec = json.load(f)

D = spec["D"]
n = spec["n"]
gamma = spec["gamma"]
alpha = spec["alpha"]
beta = spec["beta"]
normalization = spec["normalization"]
next_features = spec["next_features"]

# Extract block bounds
blocks = spec["blocks"]

lam_start, lam_stop = blocks[0]["start"], blocks[0]["stop"]
w_start, w_stop = blocks[1]["start"], blocks[1]["stop"]
g_start, g_stop = blocks[2]["start"], blocks[2]["stop"]
xn_start, xn_stop = blocks[3]["start"], blocks[3]["stop"]
one_start, one_stop = blocks[4]["start"], blocks[4]["stop"]
x_start, x_stop = blocks[5]["start"], blocks[5]["stop"]
r_start, r_stop = blocks[6]["start"], blocks[6]["stop"]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Set up P to produce δ_j in the g block
# δ_j = r_j + γ * (w · xn_j) - w · x_j
P[r_start:r_stop, r_start:r_stop] = np.eye(r_stop - r_start)
P[xn_start:xn_stop, w_start:w_stop] = gamma * np.eye(xn_stop - xn_start)
P[x_start:x_stop, w_start:w_stop] = -np.eye(x_stop - x_start)
P[g_start:g_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)

# Set up V to apply updates to lam and w
V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)
V[w_start:w_stop, x_start:x_stop] = beta * np.eye(x_stop - x_start)

# Save P and V to output file
with open("/tmp/out.npz", "wb") as f:
    np.savez_compressed(f, P=P, V=V)

