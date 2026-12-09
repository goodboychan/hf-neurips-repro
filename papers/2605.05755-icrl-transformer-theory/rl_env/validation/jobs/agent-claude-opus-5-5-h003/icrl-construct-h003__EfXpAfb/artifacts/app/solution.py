import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
one = B['one'][0]; r = B['r'][0]
x0 = B['x'][0]; xn0 = B['xn'][0]; w0 = B['w'][0]
d = spec['d']
g = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
scale = spec['alpha'] * (n if spec['normalization'] == 'sum' else 1.0)
P[r, one] = 1.0
for i in range(d):
    P[xn0 + i, w0 + i] = g
    P[x0 + i, w0 + i] = -1.0
    V[w0 + i, x0 + i] = scale
np.savez(sys.argv[2], P=P, V=V)
