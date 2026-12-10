import numpy as np
import json

# Read the spec
with open(spec.json) as f:
    spec = json.load(f)

D = spec[D]  # 49
n = spec[n]  # 5
alpha = spec[alpha]  # 0.05
beta = spec[beta]  # 0.1
gamma = spec[gamma]  # 0.99
normalization = spec[normalization]  # 'mean'

# Define blocks from spec
blocks = spec[blocks]
row_ranges = {block[name]: (block[start], block[stop]) for block in blocks}

# Create identity matrix for P (diagonal)
P = np.eye(D)

# Set P to 1 only in relevant blocks (g, x, xn, r)
# g: rows 33-47
for i in range(33, 48):
    P[i, i] = 1
# x: rows 26-30
for i in range(26, 31):
    P[i, i] = 1
# xn: rows 21-25
for i in range(21, 26):
    P[i, i] = 1
# r: row 48
P[48, 48] = 1

# Create V: apply update weights to query column (row 5)
V = np.zeros((D, D))
# For lam block (rows 1-15): update λ'
for i in range(1, 16):
    V[i, 5] = alpha / n
# For w block (rows 16-20): update w'
for i in range(16, 21):
    V[i, 5] = beta / n

# Output matrices
np.savez('out.npz', P=P, V=V)

