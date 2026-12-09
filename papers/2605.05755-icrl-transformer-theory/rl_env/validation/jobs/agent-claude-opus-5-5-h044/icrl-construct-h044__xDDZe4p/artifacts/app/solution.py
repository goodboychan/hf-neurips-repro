import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
def sl(name):
    a, b = B[name]; return slice(a, b)
def size(name):
    a, b = B[name]; return b - a
gamma = spec['gamma']
alpha = spec['alpha']
beta = spec.get('beta', 0.0) or 0.0
g_fac = gamma if spec.get('next_features', 'raw') == 'raw' else 1.0
c = float(n) if spec.get('normalization') == 'sum' else 1.0
P = np.zeros((D, D)); V = np.zeros((D, D))
d = size('w')
P[sl('r'), sl('one')] = 1.0
P[sl('xn'), sl('w')] += g_fac * np.eye(d)
P[sl('x'), sl('w')] += -np.eye(d)
if 'lam' in B and 'g' in B and size('lam') > 0:
    V[sl('lam'), sl('g')] = c * alpha * np.eye(size('lam'))
if spec['algorithm'] == 'actor-critic':
    V[sl('w'), sl('x')] = c * beta * np.eye(d)
else:
    V[sl('w'), sl('x')] = c * alpha * np.eye(d)
np.savez(sys.argv[2], P=P, V=V)
