import json
import numpy as np

# Read spec file
with open("/app/spec.json") as f:
    spec = json.load(f)

# Extract parameters
D = spec["D"]
n = spec["n"]
alpha = spec["alpha"]
gamma = spec["gamma"]
normalization = spec["normalization"]
next_features = spec["next_features"]

# Extract block bounds
blocks = spec["blocks"]
x_start, x_stop = blocks[0]["start"], blocks[0]["stop"]
xn_start, xn_stop = blocks[1]["start"], blocks[1]["stop"]
r_start, r_stop = blocks[2]["start"], blocks[2]["stop"]
one_start, one_stop = blocks[3]["start"], blocks[3]["stop"]
w_start, w_stop = blocks[4]["start"], blocks[4]["stop"]

# Initialize D x D matrices P and V with zeros
P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

# Set P to be block-diagonal with appropriate blocks
P[x_start:x_stop, x_start:x_stop] = -np.eye(x_stop - x_start)
P[xn_start:xn_stop, xn_start:xn_stop] = np.eye(xn_stop - xn_start)
P[r_start:r_stop, r_start:r_stop] = np.eye(1)

# Set V to be alpha/n times identity in the w block
V[w_start:w_stop, w_start:w_stop] = alpha / n * np.eye(w_stop - w_start)

# Save P and V to output file
np.savez_compressed("/tmp/out.npz", P=P, V=V)
