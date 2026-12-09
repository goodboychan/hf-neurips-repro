import json, sys
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']; d = spec['d']
alpha = spec['alpha']; gamma = spec['gamma']
b = {blk['name']: (blk['start'], blk['stop']) for blk in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
one = b['one'][0]; r = b['r'][0]
x0 = b['x'][0]; xn0 = b['xn'][0]; w0 = b['w'][0]
c = gamma if spec.get('next_features') == 'raw' else 1.0
P[r, one] = 1.0
for i in range(d):
    P[xn0 + i, w0 + i] = c
    P[x0 + i, w0 + i] = -1.0
scale = alpha * n if spec.get('normalization') == 'sum' else alpha
for i in range(d):
    V[w0 + i, x0 + i] = scale
np.savez(sys.argv[2], P=P, V=V)
