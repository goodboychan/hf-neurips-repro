import json
import numpy as np

# Read spec file
with open("/app/spec.json") as f:
    spec = json.load(f)

D = spec["D"]
n = spec["n"]
alpha = spec["alpha"]
beta = spec["beta"]
gamma = spec["gamma"]
normalization = spec["normalization"]
next_features = spec["next_features"]

# Extract block bounds
blocks = spec["blocks"]

lam_start, lam_stop = blocks[0]["start"], blocks[0]["stop"]
aux_start, aux_stop = blocks[1]["start"], blocks[1]["stop"]
x_start, x_stop = blocks[2]["start"], blocks[2]["stop"]
g_start, g_stop = blocks[3]["start"], blocks[3]["stop"]
w_start, w_stop = blocks[4]["start"], blocks[4]["stop"]
xn_start, xn_stop = blocks[5]["start"], blocks[5]["stop"]
one_start, one_stop = blocks[6]["start"], blocks[6]["stop"]
r_start, r_stop = blocks[7]["start"], blocks[7]["stop"]

# Initialize P and V as zero matrices
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Set up the update logic
# For each transition j in 0 to 9, compute δ_j = r_j + w · xn_j − w · x_j
# Then update λ = λ + α env spec.json Σ_j δ_j env spec.json g_j and w = w + β * Σ_j δ_j * x_j

# P matrix: we need H^T * P * H to extract the sum over j of δ_j * g_j and δ_j * x_j
# The structure of P should be such that:
# - For row g_start to g_stop-1 (g_j), column g_start to g_stop-1: P[g_start:g_stop, g_start:g_stop] should capture the g_j terms
# - For row w_start to w_stop-1 (w), column x_start to x_stop-1: P[w_start:w_stop, x_start:x_stop] should capture the x_j terms
# - For row w_start to w_stop-1 (w), column xn_start to xn_stop-1: P[w_start:w_stop, xn_start:xn_stop] should capture the xn_j terms
# - For row lam_start to lam_stop-1 (λ), column g_start to g_stop-1: P[lam_start:lam_stop, g_start:g_stop] should capture the g_j terms
# - For row lam_start to lam_stop-1 (λ), column x_start to x_stop-1: P[lam_start:lam_stop, x_start:x_stop] should capture the x_j terms
# - For row lam_start to lam_stop-1 (λ), column xn_start to xn_stop-1: P[lam_start:lam_stop, xn_start:xn_stop] should capture the xn_j terms
# - For row w_start to w_stop-1 (w), column x_start to x_stop-1: P[w_start:w_stop, x_start:x_stop] should capture the x_j terms
# - For row w_start to w_stop-1 (w), column xn_start to xn_stop-1: P[w_start:w_stop, xn_start:xn_stop] should capture the xn_j terms
# - For row w_start to w_stop-1 (w), column r_start to r_stop-1: P[w_start:w_stop, r_start:r_stop] should capture the r_j terms
# But note: δ_j = r_j + w · xn_j − w · x_j
# So we need to form P such that (H^T * P * H)[j][k] corresponds to δ_j * g_k or δ_j * x_k
# We build P as:
# P[g_start:g_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)
# P[w_start:w_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)
# P[w_start:w_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_start)
# P[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)
# P[lam_start:lam_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)
# P[lam_start:lam_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)
# P[w_start:w_stop, r_start:r_stop] = np.eye(r_stop - r_start)
# But note: the update does not divide by n, so normalization is sum
# So we do not normalize by n

# Fill P matrix
P[g_start:g_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)
V[g_start:g_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)

P[w_start:w_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)
V[w_start:w_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)

P[w_start:w_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_start)
V[w_start:w_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)

P[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)
V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)

P[lam_start:lam_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)
V[lam_start:lam_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)

P[lam_start:lam_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)
V[lam_start:lam_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)

P[w_start:w_stop, r_start:r_stop] = np.eye(r_stop - r_start)
V[w_start:w_stop, r_start:r_stop] = np.eye(r_stop - r_stop)

# V matrix: V is used in the term (1/n) * V * H * (H^T * P * H)
# The structure of V must be such that when multiplied by H, it gives the correct update
# We set V to be zero except for the blocks that contribute to the update
# For the update: (1/n) * V * H * (H^T * P * H)
# We need to ensure that the output matches the update
# So we set V such that:
# - V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)
# - V[lam_start:lam_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)
# - V[lam_start:lam_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)
# - V[w_start:w_stop, x_start:x_stop] = beta * np.eye(x_stop - x_start)
# - V[w_start:w_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)
# - V[w_start:w_stop, r_start:r_stop] = np.eye(r_stop - r_stop)
# But note: the update is applied directly to the query column, so we only need to modify the rows of lam and w
# So we set V accordingly

# Set V for lam update
V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start)
V[lam_start:lam_stop, x_start:x_stop] = -beta * np.eye(x_stop - x_start)
V[lam_start:lam_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)

# Set V for w update
V[w_start:w_stop, x_start:x_stop] = beta * np.eye(x_stop - x_start)
V[w_start:w_stop, xn_start:xn_stop] = beta * np.eye(xn_stop - xn_stop)
V[w_start:w_stop, r_start:r_stop] = np.eye(r_stop - r_stop)

# Save to output file
np.savez_compressed("/tmp/out.npz", P=P, V=V)

