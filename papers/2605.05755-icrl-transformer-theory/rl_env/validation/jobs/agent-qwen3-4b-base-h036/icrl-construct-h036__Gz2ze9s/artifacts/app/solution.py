#!/usr/bin/env python3
import json
import numpy as np

# Read the spec file
with open("spec.json") as f:
    spec = json.load(f)

# Extract parameters
D = spec["D"]
n = spec["n"]
gamma = spec["gamma"]
alpha = spec["alpha"]
normalization = spec["normalization"]
next_features = spec["next_features"]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Set diagonal of P for reward terms (r_j)
for j in range(n):
    P[48 + j, 48 + j] = 1.0

# Set P[i, 32+j] = gamma for i in 0 to 15 (for xn_j)
for j in range(n):
    for i in range(16):
        P[i, 32 + j] = gamma

# Set P[i, 16+j] = -1 for i in 0 to 15 (for x_j)
for j in range(n):
    for i in range(16):
        P[i, 16 + j] = -1.0

# Set V[i, 16+j] = alpha / n to produce the correct update
for j in range(n):
    for i in range(16):
        V[i, 16 + j] = alpha / n

# Save the matrices to output file
with open("out.npz", "wb") as f:
    np.savez_compressed(f, P=P, V=V)

print("P and V matrices computed and saved to out.npz")
