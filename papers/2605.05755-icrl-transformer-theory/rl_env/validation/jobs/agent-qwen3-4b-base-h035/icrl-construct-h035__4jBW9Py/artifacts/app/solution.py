import numpy as np
import json
import sys

# Check if correct number of arguments
if len(sys.argv) != 4:
    print("Usage: python3 solution.py spec.json H.npz out.npz")
    sys.exit(1)

# Read the spec file
with open(sys.argv[1]) as f:
    spec = json.load(f)

# Extract parameters
D = spec['D']
n = spec['n']
alpha = spec['alpha']
gamma = spec['gamma']
normalization = spec['normalization']

# Define block indices
r_start, r_stop = spec['blocks'][0]['start'], spec['blocks'][0]['stop']
xn_start, xn_stop = spec['blocks'][1]['start'], spec['blocks'][1]['stop']
x_start, x_stop = spec['blocks'][2]['start'], spec['blocks'][2]['stop']
w_start, w_stop = spec['blocks'][3]['start'], spec['blocks'][3]['stop']
one_start, one_stop = spec['blocks'][4]['start'], spec['blocks'][4]['stop']

# Read the input prompt H from the second argument
H = np.load(sys.argv[2])

# Ensure H has the correct shape: D x (n+1)
if H.shape != (D, n + 1):
    print(f"Error: H must have shape ({D}, {n+1}), got {H.shape}")
    sys.exit(1)

# Initialize matrices P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Compute the required matrices based on the SARSA update rule
# We need to compute:
#   P = (1/n) * (gamma * (sum_j xn_j * x_j^T) - sum_j x_j * x_j^T)
#   V = alpha * (1/n) * (sum_j r_j * x_j)

# Initialize accumulators
A = np.zeros((D, D))  # sum_j x_j * x_j^T
B = np.zeros((D, D))  # sum_j xn_j * x_j^T
C = np.zeros((D, D))  # sum_j r_j * x_j

# Loop over transitions j from 0 to n-1
for j in range(n):
    # Extract the feature vectors for transition j
    x_j = H[x_start:x_stop, j].reshape(-1, 1)
    xn_j = H[xn_start:xn_stop, j].reshape(-1, 1)
    r_j = H[r_start:r_stop, j].reshape(-1, 1)
    
    # Accumulate the sums
    A += np.outer(x_j, x_j)
    B += np.outer(xn_j, x_j)
    C += np.outer(r_j, x_j)

# Compute P and V
P = (gamma * B - A) / n
V = alpha * C / n

# Normalize if required
if normalization == 'sum':
    P *= n
    V *= n

# Save to output file
np.savez(sys.argv[3], P=P, V=V)
