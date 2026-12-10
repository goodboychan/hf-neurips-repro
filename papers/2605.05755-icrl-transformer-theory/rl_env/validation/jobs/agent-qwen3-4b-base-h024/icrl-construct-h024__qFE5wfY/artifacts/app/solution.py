import json
import numpy as np

# Read the spec file
with open('spec.json', 'r') as f:
    spec = json.load(f)

# Extract parameters
D = spec[D]
n = spec[n]
alpha = spec[alpha]
gamma = spec[gamma]
normalization = spec[normalization]
next_features = spec[next_features]

# Define block indices
blocks = spec[blocks]

# Create D x D zero matrices for P and V
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Define feature vectors:
# x: rows 77 to 112 (36 rows)
# xn: rows 41 to 76 (36 rows)
# r: row 0

# Create feature vectors for x and xn
x_indices = list(range(77, 113))  # rows 77 to 112
xn_indices = list(range(41, 77))   # rows 41 to 76
r_index = 0

# Create D x D matrices for x and xn
x_vec = np.eye(D)[x_indices]  # each row is a unit vector at the x index
xn_vec = np.eye(D)[xn_indices]  # each row is a unit vector at the xn index
r_vec = np.eye(D)[r_index]  # unit vector at row 0

# Construct the matrix (xn @ xn.T + r_vec @ r_vec.T)
# This ensures that (H^T * P * H)[j] = r_j + w * (xn_j - x_j)
# The x @ x.T term is omitted as it cancels out
outer_xn = np.outer(xn_vec, xn_vec)
outer_r = np.outer(r_vec, r_vec)

# Sum over the feature dimensions to get a D x D matrix
P = (1/n) * (outer_xn + outer_r)

# For V, scale by α * n to match the update rule
V = alpha * n * P

# Save to output
np.savez('out.npz', P=P, V=V)

