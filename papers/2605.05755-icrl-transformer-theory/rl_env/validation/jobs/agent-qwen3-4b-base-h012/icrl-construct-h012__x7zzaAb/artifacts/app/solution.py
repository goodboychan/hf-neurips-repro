import numpy as np
import json

# Read spec from file
with open('spec.json', 'r') as f:
    spec = json.load(f)

# Extract parameters
D = spec[d]
n = spec[n]
alpha = spec[alpha]
beta = spec[beta]
gamma = spec[gamma]
normalization = spec[normalization]
next_features = spec[next_features]

# Construct P: diagonal matrix with 1s in blocks that contribute to δ_j
P = np.eye(D)
# r_j at row 53
P[53, 53] = 1
# xn_j at rows 104-115
P[104:116, 104:116] = 1
# x_j at rows 54-65
P[54:66, 54:66] = 1
# g_j at rows 15-52
P[15:53, 15:53] = 1

# Construct V: matrix that applies the update coefficients
V = np.zeros((D, D))
# Update λ via g_j: α * δ_j * g_j
V[15:53, 15:53] = alpha
# Update w via x_j: β * δ_j * x_j → negative because of -w * x_j
V[54:66, 54:66] = -beta
# Update λ via xn_j: α * δ_j * xn_j
V[104:116, 104:116] = alpha
# Update λ via r_j: α * δ_j * r_j
V[53, 53] = alpha

# Save P and V to output file
np.savez('out.npz', P=P, V=V)

