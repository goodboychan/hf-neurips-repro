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
xn_start, xn_stop = blocks[0][start], blocks[0][stop]
w_start, w_stop = blocks[1][start], blocks[1][stop]
r_start, r_stop = blocks[2][start], blocks[2][stop]
one_start, one_stop = blocks[3][start], blocks[3][stop]
x_start, x_stop = blocks[4][start], blocks[4][stop]

# Compute P: P is designed such that H.T @ P @ H captures the feature interactions
# For SARSA, the update is: w' = w + alpha * sum_j (r_j + gamma * w.T @ xn_j - w.T @ x_j) * x_j
# We need to ensure that the attention mechanism computes the correct weighted sum
# P should be constructed to encode the reward and discounted features
# Specifically, P is set to have identity-like structure in the x and xn blocks, and zero elsewhere
# V is set to be a matrix that amplifies the correct features

# Set P to identity in x and xn blocks (for x_j and xn_j)
P[x_start:x_stop, x_start:x_stop] = np.eye(x_stop - x_start)
P[xn_start:xn_stop, xn_start:xn_stop] = np.eye(xn_stop - xn_start)

# Set P to have a negative diagonal in the x block to represent -w.T @ x_j
# But note: the update is w' = w + alpha * sum_j (r_j + gamma * w.T @ xn_j - w.T @ x_j) * x_j
# So the term -w.T @ x_j is captured by P in the x block
# We need to set P to have a negative identity in x block for the -w.T @ x_j term
# However, the attention mechanism computes (H.T @ P @ H), so we need to place the negative term in the x block
# Since the update is linear, we can set P[x_start:x_stop, x_start:x_stop] = -np.eye(x_stop - x_start)
# But we already have positive identity in x for the x_j term, so we need to subtract
# Actually, the correct structure is that P should encode the reward and the discounted features
# Let's reframe: the update is sum_j (r_j + gamma * w.T @ xn_j - w.T @ x_j) * x_j
# So the attention mechanism should compute: sum_j (r_j * x_j + gamma * w.T @ xn_j * x_j - w.T @ x_j * x_j)
# This means that in P, we need:
# - A diagonal block in x for the -w.T @ x_j term (negative)
# - A diagonal block in xn for the gamma * w.T @ xn_j term (positive)
# - A diagonal block in r for the r_j term (positive)
# But r is a scalar, so we need to place it in the r block
# Since r_j is in row r_start, we place a 1 in P[r_start, r_start]
# And since x_j is in the x block, we place a -1 in P[x_start:x_stop, x_start:x_stop]
# And since xn_j is in the xn block, we place a gamma in P[xn_start:xn_stop, xn_start:xn_stop]

# Set P for reward term (r_j)
P[r_start, r_start] = 1.0

# Set P for -w.T @ x_j term (negative)
P[x_start:x_stop, x_start:x_stop] = -np.eye(x_stop - x_start)

# Set P for gamma * w.T @ xn_j term (positive)
P[xn_start:xn_stop, xn_start:xn_stop] = gamma * np.eye(xn_stop - xn_start)

# Set V to identity matrix to ensure the correct scaling
V = np.eye(D, dtype=np.float64)

# Save to output file
np.savez_compressed('/tmp/out.npz', P=P, V=V)

