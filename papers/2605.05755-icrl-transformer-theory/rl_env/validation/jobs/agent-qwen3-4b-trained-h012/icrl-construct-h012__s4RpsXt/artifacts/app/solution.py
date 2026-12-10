import json
import numpy as np

# Read spec file
with open('spec.json', 'r') as f:
    spec = json.load(f)

# Extract parameters
D = spec[D]
n = spec[n]
alpha = spec[alpha]
beta = spec[beta]
gamma = spec[gamma]
normalization = spec[normalization]
next_features = spec[next_features]

# Define block row ranges
blocks = spec[blocks]
w_start, w_stop = blocks[0][start], blocks[0][stop]
aux_start, aux_stop = blocks[1][start], blocks[1][stop]
g_start, g_stop = blocks[2][start], blocks[2][stop]
r_start, r_stop = blocks[3][start], blocks[3][stop]
x_start, x_stop = blocks[4][start], blocks[4][stop]
lam_start, lam_stop = blocks[5][start], blocks[5][stop]
xn_start, xn_stop = blocks[6][start], blocks[6][stop]
one_start, one_stop = blocks[7][start], blocks[7][stop]

# Initialize zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Compute P and V such that the layer performs the update
# The update is: out = H + (1/n) * V * H * (H^T @ P @ H)
# We want the output in the query column (row 10) to match the update
# The update for λ: λ' = λ + α * Σ_j δ_j * g_j
# The update for w: w' = w + β * Σ_j δ_j * x_j
# δ_j = r_j + w * xn_j - w * x_j

# P matrix: P[i,j] = 0 for all i,j except:
# - For row i in [g_start, g_stop): P[i, j] = alpha for j in [0,9]
# - For row i in [x_start, x_stop): P[i, j] = beta for j in [0,9]
# - For row i in [xn_start, xn_stop): P[i, j] = -beta for j in [0,9]
# - For row i in [r_start, r_stop): P[i, j] = 1 for j in [0,9]
# - For row i in [w_start, w_stop): P[i, j] = 0
# - For row i in [lam_start, lam_stop): P[i, j] = alpha for j in [0,9]
# - For row i in [one_start, one_stop): P[i, j] = 0

# Fill P matrix
for j in range(n):
    for i in range(g_start, g_stop):
        P[i, j] = alpha
    for i in range(x_start, x_stop):
        P[i, j] = beta
    for i in range(xn_start, xn_stop):
        P[i, j] = -beta
    for i in range(r_start, r_stop):
        P[i, j] = 1

# V matrix is zero because the update is applied via the attention mechanism
# and the projection is handled by the structure of the attention term
# V[i,j] = 0 for all i,j

# Save P and V to output file
np.savez('out.npz', P=P, V=V)
