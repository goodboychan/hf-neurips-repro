import numpy as np
import json

# Read spec
with open('spec.json', 'r') as f:
    spec = json.load(f)

D = spec[d]
n = spec[n]
gamma = spec[gamma]
alpha = spec[alpha]
beta = spec[beta]
normalization = spec[normalization]
next_features = spec[next_features]

# Define blocks from spec
blocks = spec[blocks]

# Create identity matrix for P (diagonal with 1s in context columns 0 to 19)
P = np.eye(D)
P[20:, 20:] = 0  # Ensure only context columns are active

# Create V matrix: zero everywhere, except in lam and w blocks
V = np.zeros((D, D))

# For lam block (rows 0-4), update λ: α * (1/n) * sum_j δ_j * g_j
# We set V[i, j] = α / n for i in [0,4] and j in [0,19]
for j in range(n):
    V[0:5, j] = alpha / n

# For w block (rows 27-41), update w: β * (1/n) * sum_j δ_j * x_j
# We set V[i, j] = β / n for i in [27,41] and j in [0,19]
for j in range(n):
    V[27:42, j] = beta / n

# Save matrices to output
np.savez('out.npz', P=P, V=V)

