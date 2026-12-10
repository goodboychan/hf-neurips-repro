import numpy as np
import json
import sys

# Parse input arguments
spec_json = sys.argv[1]
out_npz = sys.argv[2]

# Load spec
with open(spec_json, "r") as f:
    spec = json.load(f)

# Extract parameters
D = spec["D"]
n = spec["n"]
alpha = spec["alpha"]
gamma = spec["gamma"]
normalization = spec["normalization"]
next_features = spec["next_features"]

# Define block boundaries
blocks = spec["blocks"]

# Initialize matrices P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Extract block ranges
x_start, x_stop = blocks[0]["start"], blocks[0]["stop"]
r_start, r_stop = blocks[1]["start"], blocks[1]["stop"]
xn_start, xn_stop = blocks[2]["start"], blocks[2]["stop"]
w_start, w_stop = blocks[4]["start"], blocks[4]["stop"]

# Compute sum of x_j * xn_j^T and x_j * x_j^T
sum_xn_x = np.zeros((D, D))
sum_x_x = np.zeros((D, D))

for j in range(n):
    # Extract x_j: rows x_start to x_stop-1, column j
    x_j = np.zeros(D)
    x_j[x_start:x_stop] = 1.0
    # Extract xn_j: rows xn_start to xn_stop-1, column j
    xn_j = np.zeros(D)
    xn_j[xn_start:xn_stop] = 1.0
    # Outer products
    sum_xn_x += np.outer(x_j, xn_j)
    sum_x_x += np.outer(x_j, x_j)

# Compute P and V
P = (1.0 / n) * (gamma * sum_xn_x - sum_x_x)
V = alpha * np.eye(D)

# Save to output
np.savez(out_npz, P=P, V=V)

