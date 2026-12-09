import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']; a = spec['alpha']; g = spec['gamma']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
x0, x1 = B['x']; xn0, xn1 = B['xn']; w0, w1 = B['w']
r0 = B['r'][0]; o0 = B['one'][0]
d = x1 - x0
gc = g if spec.get('next_features', 'raw') == 'raw' else 1.0
P[r0, o0] = 1.0
P[xn0:xn1, w0:w1] = gc * np.eye(d)
P[x0:x1, w0:w1] = -np.eye(d)
vc = a * n if spec.get('normalization', 'sum') == 'sum' else a
V[w0:w1, x0:x1] = vc * np.eye(d)
np.savez(sys.argv[2], P=P, V=V)
