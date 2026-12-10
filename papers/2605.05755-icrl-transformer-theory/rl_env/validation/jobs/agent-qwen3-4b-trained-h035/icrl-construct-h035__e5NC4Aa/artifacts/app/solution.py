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

# Extract block row ranges
blocks = spec[blocks]
r_start, r_stop = blocks[0][start], blocks[0][stop]
xn_start, xn_stop = blocks[1][start], blocks[1][stop]
x_start, x_stop = blocks[2][start], blocks[2][stop]
w_start, w_stop = blocks[3][start], blocks[3][stop]
one_start, one_stop = blocks[4][start], blocks[4][stop]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Define basis vectors for the blocks
r_vec = np.zeros(D)
xn_vec = np.zeros(D)
x_vec = np.zeros(D)
w_vec = np.zeros(D)
one_vec = np.zeros(D)

# Set block vectors
r_vec[r_start:r_stop] = 1.0
xn_vec[xn_start:xn_stop] = 1.0
x_vec[x_start:x_stop] = 1.0
w_vec[w_start:w_stop] = 1.0
one_vec[one_start:one_stop] = 1.0

# Compute P and V based on SARSA update
# The update is: w' = w + alpha * (1/n) * sum_j (r_j + gamma * w · xn_j - w · x_j) * x_j
# This corresponds to: V * H * (H^T * P * H)
# We need to define P and V such that the layer computes the correct update.
# P should enforce the linear combination of the features in the update.
# Specifically, P must be designed so that H^T * P * H gives the sum of δ_j * x_j
# We define P to be a diagonal matrix with entries only in the x block and the one block.
# The term (r_j + gamma * w · xn_j - w · x_j) * x_j implies that P should pick up the x_j terms.
# So, P is set to have 1 in the x block (x_start to x_stop-1) and 0 elsewhere.
# V is set to have 1 in the w block (w_start to w_stop-1) and 0 elsewhere.

# Set P to have 1 in the x block and 0 elsewhere
P[x_start:x_stop, x_start:x_stop] = 1.0

# Set V to have 1 in the w block and 0 elsewhere
V[w_start:w_stop, w_start:w_stop] = 1.0

# Save to output file
np.savez_compressed('out.npz', P=P, V=V)
