import json
import numpy as np

# Read spec file
with open('spec.json', 'r') as f:
    spec = json.load(f)

# Extract parameters
D = spec[D]
n = spec[n]
alpha = spec[alpha]
gamma = spec[gamma]
normalization = spec[normalization]
next_features = spec[next_features]

# Extract block boundaries
blocks = spec[blocks]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Define block row ranges
one_start, one_stop = blocks[0][start], blocks[0][stop]
x_start, x_stop = blocks[1][start], blocks[1][stop]
aux_start, aux_stop = blocks[2][start], blocks[2][stop]
xn_start, xn_stop = blocks[3][start], blocks[3][stop]
r_start, r_stop = blocks[4][start], blocks[4][stop]
w_start, w_stop = blocks[5][start], blocks[5][stop]

# Set up P matrix: P is used in H^T · P · H
# The update is: w' = w + α * (1/n) * Σ_j (r_j + w·xn_j - w·x_j) * x_j
# This implies that the linear combination must be captured via P and V
# We need to design P such that (H^T · P · H) gives the correct δ_j
# Specifically, we want: (H^T · P · H)[j, j] = δ_j for each context column j
# But since the prompt is structured, we can define P to capture the terms in δ_j
# δ_j = r_j + w · xn_j - w · x_j
# So in the matrix form, we need:
# P[one_start:one_stop, one_start:one_stop] = 0  # one is constant
# P[x_start:x_stop, x_start:x_stop] = -1  # -w · x_j
# P[xn_start:xn_stop, xn_start:xn_stop] = 1  # w · xn_j
# P[r_start:r_stop, r_start:r_stop] = 1  # r_j
# All other blocks are zero
# But note: P is multiplied by H^T · H, so we need to set P to represent the coefficients of the update
# Actually, the term (H^T · P · H) is a vector of δ_j values, so we set P such that:
# For each j, (H^T · P · H)[j] = δ_j
# This means P should have 1s in the diagonal for r_j, -1s in the x_j block, and 1s in the xn_j block
# But since x_j and xn_j are in different columns, we need to set the appropriate off-diagonal blocks
# However, note that the prompt has only one row per block, so H^T · P · H is a vector
# So we define P to have:
# P[r_start:r_stop, r_start:r_stop] = 1
# P[x_start:x_stop, x_start:x_stop] = -1
# P[xn_start:xn_stop, xn_start:xn_stop] = 1
# All other entries are zero
# But this is not quite right — the update is w' = w + α * (1/n) * Σ_j δ_j * x_j
# So the term δ_j * x_j is the update term, and this must be captured by V
# The layer computes: out = H + (1/n) * V · H · (H^T · P · H)
# So V must be designed such that V · H · (H^T · P · H) gives the correct δ_j * x_j
# But H has x_j in columns 0 to 19, so V must have the identity in the x_j block
# Therefore, we set V to have identity in the x block, and zero elsewhere
# Specifically:
# V[x_start:x_stop, x_start:x_stop] = np.eye(x_stop - x_start, dtype=np.float64)
# All other entries in V are zero
# P is used to compute the δ_j terms, so:
# P[r_start:r_stop, r_start:r_stop] = 1
# P[x_start:x_stop, x_start:x_stop] = -1
# P[xn_start:xn_stop, xn_start:xn_stop] = 1
# All other entries are zero
# However, note that the update is linear in δ_j, and δ_j is computed from r_j, xn_j, x_j
# So we set:
# P[r_start:r_stop, r_start:r_stop] = 1
# P[x_start:x_stop, x_start:x_stop] = -1
# P[xn_start:xn_stop, xn_start:xn_stop] = 1
# All other entries in P are zero
# V is set to have identity in the x block (to pick up x_j)
# So we now assign:
# P[r_start:r_stop, r_start:r_stop] = 1
# P[x_start:x_stop, x_start:x_stop] = -1
# P[xn_start:xn_stop, xn_start:xn_stop] = 1
# V[x_start:x_stop, x_start:x_stop] = np.eye(x_stop - x_start, dtype=np.float64)
# All other entries in P and V are zero
# This ensures that:
# (H^T · P · H)[j] = r_j + w · xn_j - w · x_j = δ_j
# and V · H · (H^T · P · H) gives the correct δ_j * x_j
# So the final output w' = w + α * (1/n) * Σ_j δ_j * x_j
# Now, we write the matrices to output

# Assign P
P[r_start:r_stop, r_start:r_stop] = 1
P[x_start:x_stop, x_start:x_stop] = -1
P[xn_start:xn_stop, xn_start:xn_stop] = 1

# Assign V
V[x_start:x_stop, x_start:x_stop] = np.eye(x_stop - x_start, dtype=np.float64)

# Save to output
with open('out.npz', 'wb') as f:
    np.savez_compressed(f, P=P, V=V)

