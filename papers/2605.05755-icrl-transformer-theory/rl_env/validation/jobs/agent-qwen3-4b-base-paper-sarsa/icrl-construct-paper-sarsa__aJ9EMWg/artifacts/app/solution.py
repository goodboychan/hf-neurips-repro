import numpy as np
import json

# Read spec from file
with open('spec.json', 'r') as f:
    spec = json.load(f)

D = spec['D']
n = spec['n']
alpha = spec['alpha']
gamma = spec['gamma']
normalization = spec['normalization']

# Extract block indices
x_start, x_stop = spec['blocks'][0]['start'], spec['blocks'][0]['stop']
xn_start, xn_stop = spec['blocks'][1]['start'], spec['blocks'][1]['stop']
r_start, r_stop = spec['blocks'][2]['start'], spec['blocks'][2]['stop']
one_start, one_stop = spec['blocks'][3]['start'], spec['blocks'][3]['stop']
w_start, w_stop = spec['blocks'][4]['start'], spec['blocks'][4]['stop']

# Define P and V
P = np.zeros((D, D))
V = np.zeros((D, D))

# Set diagonal entries for P
for i in range(x_start, x_stop):
    P[i, i] = 1
for i in range(xn_start, xn_stop):
    P[i, i] = gamma
for i in range(r_start, r_stop):
    P[i, i] = 1
for i in range(x_start, x_stop):
    P[i, i] = -1

# Set V to capture the update coefficient
for i in range(w_start, w_stop):
    for j in range(x_start, x_stop):
        V[i, j] = alpha * (1 / n)

# Save to output
np.savez('/app/out.npz', P=P, V=V)\n
