import numpy as np
import json

# Read spec from file
with open('spec.json') as f:
    spec = json.load(f)

D = spec[d]
n = spec[n]
gamma = spec[gamma]
alpha = spec[alpha]
beta = spec[beta]
normalization = spec[normalization]
next_features = spec[next_features]

# Define block indices and row ranges
blocks = spec[blocks]
block_rows = {}
for b in blocks:
    block_rows[b[name]] = (b[start], b[stop])

# Initialize D x D matrices P and V with zeros
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# The update is:
# δ_j = r_j + w * xn_j - w * x_j
# λ' = λ + α * (1/n) * Σ_j δ_j * g_j
# w' = w + β * (1/n) * Σ_j δ_j * x_j

# We want:
# (1/n) * V @ H @ (H.T @ P @ H)[10] = α * Σ_j δ_j * g_j
# (1/n) * V @ H @ (H.T @ P @ H)[10] = β * Σ_j δ_j * x_j

# The matrix H has non-zero entries only in specific blocks:
# - xn: rows 0-15, columns 0-9
# - x: rows 16-31, columns 0-9
# - r: row 32, column j
# - g: rows 84-117, column j

# We define P such that (H.T @ P @ H)[10, j] = g_j for j in 0..9
# and (H.T @ P @ H)[10, j] = x_j for j in 0..9
# and (H.T @ P @ H)[10, j] = r_j for j in 0..9

# This is achieved by setting P to identity on the relevant blocks:
# - g block: rows 84-117, columns 84-117
# - x block: rows 16-31, columns 16-31
# - xn block: rows 0-15, columns 0-15
# - r block: row 32, column 32

P[84:118, 84:118] = np.eye(D - 84)
P[16:32, 16:32] = np.eye(16)
P[0:16, 0:16] = np.eye(16)

# For the r_j term, we set P[32, 32] = 1
P[32, 32] = 1

# Now, V must be set such that:
# V @ H @ (H.T @ P @ H)[10] produces the correct update terms.
# We want:
# (1/n) * V @ H @ (H.T @ P @ H)[10] = α * Σ_j δ_j * g_j
# (1/n) * V @ H @ (H.T @ P @ H)[10] = β * Σ_j δ_j * x_j

# The term Σ_j δ_j * g_j = Σ_j (r_j g_j + w * xn_j g_j - w * x_j g_j)
# The term Σ_j δ_j * x_j = Σ_j (r_j x_j + w * xn_j x_j - w * x_j x_j)

# So we need V to extract the g_j and x_j terms.

# We set V such that:
# V[10, 84:118] = alpha * np.ones(D - 84)  # for g_j
# V[10, 16:32] = beta * np.ones(16)        # for x_j
# V[10, 0:16] = 0
# V[10, 32] = 0

V[10, 84:118] = alpha * np.ones(D - 84)
V[10, 16:32] = beta * np.ones(16)

# Save the matrices to output file
np.savez('out.npz', P=P, V=V)

