import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
def s(name):
    a, b = B[name]; return slice(a, b)
alpha = spec['alpha']; gamma = spec['gamma']
g = gamma if spec.get('next_features') == 'raw' else 1.0
scale = n if spec.get('normalization') == 'sum' else 1.0
d = B['w'][1] - B['w'][0]
P = np.zeros((D, D)); V = np.zeros((D, D))
P[s('r'), s('one')] = 1.0
P[s('xn'), s('w')] = g * np.eye(d)
P[s('x'), s('w')] = -np.eye(d)
V[s('w'), s('x')] = alpha * scale * np.eye(d)
np.savez(sys.argv[2], P=P, V=V)
