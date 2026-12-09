import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
alpha = spec['alpha']; gamma = spec['gamma']
g = gamma if spec.get('next_features', 'raw') == 'raw' else 1.0
P = np.zeros((D, D)); V = np.zeros((D, D))
w0, w1 = B['w']; x0, x1 = B['x']; n0, n1 = B['xn']; r0, r1 = B['r']; o0, o1 = B['one']
d = w1 - w0
P[r0, o0] = 1.0
P[n0:n1, w0:w1] = g * np.eye(d)
P[x0:x1, w0:w1] = -np.eye(d)
scale = alpha * (n if spec.get('normalization', 'mean') == 'sum' else 1.0)
V[w0:w1, x0:x1] = scale * np.eye(d)
np.savez(sys.argv[2], P=P, V=V)
