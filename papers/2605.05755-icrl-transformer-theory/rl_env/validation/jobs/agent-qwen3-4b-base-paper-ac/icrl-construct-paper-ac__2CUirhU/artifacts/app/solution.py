import numpy as np
import json

# Read spec from file
with open("/app/spec.json") as f:
    spec = json.load(f)

# Extract parameters
D = spec["D"]
n = spec["n"]

# Define block indices
blocks = spec["blocks"]

# Extract block ranges
x_start, x_stop = blocks[0]["start"], blocks[0]["stop"]
g_start, g_stop = blocks[3]["start"], blocks[3]["stop"]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Compute P and V based on the update rules
# P should capture the critic's features from g_j
# V should capture the actor's features from x_j

for j in range(n):
    # g_j vector: non-zero in g block
    g_j = np.zeros(D)
    g_j[g_start:g_stop] = 1.0
    
    # x_j vector: non-zero in x block
    x_j = np.zeros(D)
    x_j[x_start:x_stop] = 1.0
    
    # Set P to be (1/n) * (g_j * g_j^T)
    P += (1.0 / n) * np.outer(g_j, g_j)
    
    # Set V to be (1/n) * (x_j * x_j^T)
    V += (1.0 / n) * np.outer(x_j, x_j)

# Save the matrices to output
np.savez("/app/solution.npz", P=P, V=V)
