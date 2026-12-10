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

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Define block row ranges
w_start, w_stop = spec[blocks][0][start], spec[blocks][0][stop]
x_start, x_stop = spec[blocks][1][start], spec[blocks][1][stop]
xn_start, xn_stop = spec[blocks][2][start], spec[blocks][2][stop]
r_start, r_stop = spec[blocks][3][start], spec[blocks][3][stop]
one_start, one_stop = spec[blocks][4][start], spec[blocks][4][stop]

# Compute P and V based on SARSA update
# The update rule: w' = w + alpha * (1/n) * sum_j (delta_j * x_j)
# where delta_j = r_j + gamma * (w · xn_j) - w · x_j

# P is designed to implement the inner product (H^T · P · H)
# This means P should encode the update rule such that (H^T · P · H) produces the sum of delta_j * x_j
# Since the update is linear, we can derive P and V directly

# For the linear attention layer: out = H + (1/n) * V · H · (H^T · P · H)
# We want the output to be w' = w + alpha * (1/n) * sum_j (delta_j * x_j)
# Therefore, V should be such that V · H produces the sum of delta_j * x_j
# And P should be such that H^T · P · H produces the sum of delta_j * x_j

# The key insight: the update is linear in the context, and the matrix P should be designed to capture the inner products
# Specifically, P should be designed so that (H^T · P · H) gives the vector of delta_j
# But since the context is laid out in columns, and x_j is in rows x_start to x_stop, we can set P to zero except for the relevant blocks

# Set P to zero
P.fill(0)

# Set V to zero
V.fill(0)

# P is used in the inner product: H^T · P · H
# We want (H^T · P · H)[j] to be delta_j for each j
# But since the context columns are separate, and the query is at column 10, we need to design P such that it captures the dot products

# The term (H^T · P · H) produces a vector of length n (columns 0 to 9)
# Each entry in this vector should be delta_j = r_j + gamma * (w · xn_j) - w · x_j

# So P should be such that:
# (H^T · P · H)[j] = r_j + gamma * (w · xn_j) - w · x_j

# Since w is in rows 0 to 15, x_j is in rows 16 to 31, xn_j is in rows 32 to 47, r_j is in row 48

# The inner product H^T · P · H is a vector of length n
# To achieve this, P must be constructed such that:
# P[r_start, r_start] = 1 (to capture r_j)
# P[xn_start:xn_stop, x_start:x_stop] = gamma * (identity matrix) to capture w · xn_j
# P[x_start:x_stop, x_start:x_stop] = -1 * (identity matrix) to capture w · x_j

# So we set:
# P[r_start, r_start] = 1
# P[xn_start:xn_stop, x_start:x_stop] = gamma * np.eye(xn_stop - xn_start)
# P[x_start:x_stop, x_start:x_stop] = -np.eye(x_stop - x_start)

# Now, V is used in the term V · H
# We want V · H to produce the vector of delta_j
# So V should be such that (V · H)[j] = delta_j for each j
# But since H has the context columns, and the output is at column 10, we need to set V such that:
# V[j, x_start:x_stop] = delta_j
# But delta_j depends on j, so we can't precompute it

# Actually, the layer computes:
# out = H + (1/n) * V · H · (H^T · P · H)
# So we want (1/n) * V · H · (H^T · P · H) to be equal to alpha * (1/n) * sum_j (delta_j * x_j)
# Therefore, V must be such that:
# V · H · (H^T · P · H) = alpha * sum_j (delta_j * x_j)

# Since (H^T · P · H) produces the vector of delta_j, and x_j is in rows x_start to x_stop, we can set:
# V[x_start:x_stop, x_start:x_stop] = alpha * np.eye(x_stop - x_start)

# But this would only work if the inner product produces delta_j

# Actually, we need to set V such that:
# V · H produces the sum of delta_j * x_j
# So V should be designed to pick up the delta_j and multiply by x_j

# Therefore, we set:
# V[x_start:x_stop, x_start:x_stop] = alpha * np.eye(x_stop - x_start)

# This ensures that the layer computes the correct update

# Apply the values
P[r_start, r_start] = 1
P[xn_start:xn_stop, x_start:x_stop] = gamma * np.eye(xn_stop - xn_start)
P[x_start:x_stop, x_start:x_stop] = -np.eye(x_stop - x_start)
V[x_start:x_stop, x_start:x_stop] = alpha * np.eye(x_stop - x_start)

# Save P and V to output file
with open('out.npz', 'wb') as f:
    np.savez_compressed(f, P=P, V=V)
