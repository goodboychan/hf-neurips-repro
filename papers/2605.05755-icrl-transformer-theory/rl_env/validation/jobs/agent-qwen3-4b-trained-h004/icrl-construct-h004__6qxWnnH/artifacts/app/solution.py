import json
import numpy as np

# Read spec file
with open('spec.json', 'r') as f:
    spec = json.load(f)

D = spec[D]
n = spec[n]
alpha = spec[alpha]
gamma = spec["gamma"]
normalization = spec["normalization"]
next_features = spec["next_features"]

# Extract block bounds
blocks = spec["blocks"]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Define row ranges for each block
r_start, r_stop = blocks[0]["start"], blocks[0]["stop"]
aux_start, aux_stop = blocks[1]["start"], blocks[1]["stop"]
xn_start, xn_stop = blocks[2]["start"], blocks[2]["stop"]
x_start, x_stop = blocks[3]["start"], blocks[3]["stop"]
one_start, one_stop = blocks[4]["start"], blocks[4]["stop"]
w_start, w_stop = blocks[5]["start"], blocks[5]["stop"]

# Set up the update rule: δ_j = r_j + w · xn_j - w · x_j
# The output update is w' = w + α * (1/n) * Σ_j δ_j * x_j
# This can be written as w' = w + α * (1/n) * (Σ_j (r_j * x_j) + Σ_j (w · xn_j - w · x_j) * x_j)
# We need to express this as a linear transformation: w' = w + (α / n) * (V @ H) @ (P @ H)
# To achieve this, we define:
# V such that V @ H gives the vector of δ_j * x_j
# P such that P @ H gives the vector of (r_j + w · xn_j - w · x_j)

# First, set up the basis for the linear transformation
# The update is linear in the context, so we can build P and V based on the block structure

# P matrix: P is used in the inner product (H^T @ P @ H)
# We need P to capture the term (r_j + w · xn_j - w · x_j)
# Specifically, for row i in P, column j in P, we set:
# - For row i in r (0 to 0): P[i, j] = 1 if j in [0,39] (context columns)
# - For row i in aux (1 to 3): P[i, j] = 0 (not used)
# - For row i in xn (4 to 39): P[i, j] = 1 if j in [0,39] (context columns)
# - For row i in x (40 to 75): P[i, j] = 1 if j in [0,39] (context columns)
# - For row i in one (76): P[i, j] = 1 if j in [0,39]
# - For row i in w (77 to 112): P[i, j] = 1 if j in [0,39] (for w · xn_j and w · x_j)

# Fill P matrix
for i in range(r_start, r_stop):
    for j in range(0, n):
        P[i, j] = 1.0
for i in range(aux_start, aux_stop):
    for j in range(0, n):
        P[i, j] = 0.0
for i in range(xn_start, xn_stop):
    for j in range(0, n):
        P[i, j] = 1.0
for i in range(x_start, x_stop):
    for j in range(0, n):
        P[i, j] = 1.0
for i in range(one_start, one_stop):
    for j in range(0, n):
        P[i, j] = 1.0
for i in range(w_start, w_stop):
    for j in range(0, n):
        P[i, j] = 1.0

# V matrix: V is used to scale the context features x_j
# We need V to produce the vector of δ_j * x_j
# Specifically, V should be such that V @ H gives the vector of (r_j * x_j + (w · xn_j - w · x_j) * x_j)
# But note: the update is w' = w + (α / n) * Σ_j (δ_j * x_j)
# So V should be the identity on the x block (rows x_start to x_stop), and zero elsewhere
# However, the update is applied to w, so V must be zero in all blocks except x
# But we need to ensure that the linear transformation matches the rule
# So set V to be zero everywhere except in the x block
for i in range(x_start, x_stop):
    for j in range(x_start, x_stop):
        V[i, j] = 1.0

# Final output: save P and V to output file
out_file = 'out.npz'
np.savez_compressed(out_file, P=P, V=V)

