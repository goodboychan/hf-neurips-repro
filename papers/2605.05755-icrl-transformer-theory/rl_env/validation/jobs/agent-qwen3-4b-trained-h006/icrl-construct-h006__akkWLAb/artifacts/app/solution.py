import json
import numpy as np

# Read the spec file
with open("/app/spec.json") as f:
    spec = json.load(f)

D = spec["D"]
n = spec["n"]
alpha = spec["alpha"]
beta = spec["beta"]
gamma = spec["gamma"]
normalization = spec["normalization"]
next_features = spec["next_features"]

# Extract block bounds
blocks = spec["blocks"]
x_start, x_stop = blocks[0]["start"], blocks[0]["stop"]
one_start, one_stop = blocks[1]["start"], blocks[1]["stop"]
xn_start, xn_stop = blocks[2]["start"], blocks[2]["stop"]
lam_start, lam_stop = blocks[3]["start"], blocks[3]["stop"]
r_start, r_stop = blocks[4]["start"], blocks[4]["stop"]
w_start, w_stop = blocks[5]["start"], blocks[5]["stop"]
g_start, g_stop = blocks[6]["start"], blocks[6]["stop"]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Set up P matrix to encode the update rules
# For λ: α * (1/n) * Σ_j δ_j * g_j
# For w: β * (1/n) * Σ_j δ_j * x_j
# δ_j = r_j + w * xn_j - w * x_j

# P[x_start:x_stop, g_start:g_stop] = α * np.eye(g_stop - g_start)
P[x_start:x_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)

# P[x_start:x_stop, x_start:x_stop] = β * np.eye(x_stop - x_start)
P[x_start:x_stop, x_start:x_stop] = beta * np.eye(x_stop - x_start)

# P[r_start:r_stop, x_start:x_stop] = np.eye(x_stop - x_start)
P[r_start:r_stop, x_start:x_stop] = np.eye(x_stop - x_start)

# P[r_start:r_stop, xn_start:xn_stop] = np.eye(xn_stop - xn_start)
P[r_start:r_stop, xn_start:xn_stop] = np.eye(xn_stop - xn_start)

# Set V to identity in query row (row 20)
V[20, 20] = 1.0

# Save matrices to output file
output_file = "/tmp/out.npz"
np.savez_compressed(output_file, P=P, V=V)

print(f"Matrices P and V saved to {output_file}")
