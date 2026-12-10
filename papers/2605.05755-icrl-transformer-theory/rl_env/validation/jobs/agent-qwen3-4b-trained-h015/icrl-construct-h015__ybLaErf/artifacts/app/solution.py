import numpy as np

d = 23
n = 20
alpha = 0.2
gamma = 0.5

# Load spec
with open("spec.json") as f:
    spec = np.load(f, allow_pickle=True).item()

# Extract block ranges
one_start, one_stop = spec["blocks"][0]["start"], spec["blocks"][0]["stop"]
x_start, x_stop = spec["blocks"][1]["start"], spec["blocks"][1]["stop"]
xn_start, xn_stop = spec["blocks"][2]["start"], spec["blocks"][2]["stop"]
w_start, w_stop = spec["blocks"][3]["start"], spec["blocks"][3]["stop"]
aux_start, aux_stop = spec["blocks"][4]["start"], spec["blocks"][4]["stop"]
r_start, r_stop = spec["blocks"][5]["start"], spec["blocks"][5]["stop"]

# Initialize D x D matrices P and V with zeros
P = np.zeros((d, d), dtype=np.float64)
V = np.zeros((d, d), dtype=np.float64)

# Set up P matrix
P[x_start:x_stop, x_start:x_stop] = -1
P[xn_start:xn_stop, xn_start:xn_stop] = 1
P[r_start:r_stop, r_start:r_stop] = 1

# Set up V matrix
V[x_start:x_stop, x_start:x_stop] = alpha / n

# Save P and V to output file
np.savez_compressed("out.npz", P=P, V=V)

