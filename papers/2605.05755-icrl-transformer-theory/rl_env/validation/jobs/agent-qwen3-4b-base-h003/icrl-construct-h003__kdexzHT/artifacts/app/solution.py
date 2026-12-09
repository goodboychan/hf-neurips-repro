import numpy as np
import json

# Read the spec file
with open('spec.json') as f:
    spec = json.load(f)

# Extract parameters
D = spec[D]
n = spec[n]
alpha = spec[alpha]
gamma = spec[gamma]
normalization = spec[normalization]
next_features = spec[next_features]

# Define the blocks and their row ranges
blocks = spec[blocks]

# We need to compute P and V such that:
# out = H + (1/n) * V * H * (H^T * P * H)
# produces w' = w + α * (1/n) * Σ_j δ_j * x_j
# where δ_j = r_j + w · xn_j − w · x_j

# The key is to design P and V so that:
# (H^T * P * H)[j] = δ_j
# and V * x_j = δ_j * x_j

# Since δ_j = r_j + w · xn_j − w · x_j,
# we need P to extract r_j, xn_j, and x_j from the prompt.

# The prompt structure:
# - x_j in rows 1-6 (columns 0-19)
# - xn_j in rows 10-15 (columns 0-19)
# - r_j in row 16 (column 20)
# - w in rows 17-22 (column 20)

# We will construct P as a diagonal matrix where:
# - P[16, 16] = 1 (to extract r_j)
# - P[10:16, 10:16] = 1 (to extract xn_j)
# - P[1:6, 1:6] = 1 (to extract x_j)
# This ensures that H^T * P * H produces the correct δ_j values.

# For V, we need to scale the x_j features by α.
# So we set V to a diagonal matrix with:
# - V[1:6, 1:6] = alpha
# - All other entries zero

# Construct P and V
P = np.eye(D, dtype=np.float64)
# Set the diagonal entries for the relevant blocks
P[16, 16] = 1.0
P[10:16, 10:16] = 1.0
P[1:6, 1:6] = 1.0

# Construct V
V = np.eye(D, dtype=np.float64)
V[1:6, 1:6] = alpha

# Save to output
with open('out.npz', 'wb') as f:
    np.savez_compressed(f, P=P, V=V)

