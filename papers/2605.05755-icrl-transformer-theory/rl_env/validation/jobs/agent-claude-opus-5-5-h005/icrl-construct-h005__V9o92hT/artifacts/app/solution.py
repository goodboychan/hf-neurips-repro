import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
def sl(name): a, b = B[name]; return slice(a, b)
gamma = spec['gamma']
g = gamma if spec.get('next_features', 'raw') == 'raw' else 1.0
scale = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
alpha = spec['alpha']; beta = spec.get('beta')
P = np.zeros((D, D)); V = np.zeros((D, D))
d = B['w'][1] - B['w'][0]
I = np.eye(d)
P[B['r'][0], B['one'][0]] = 1.0
P[sl('xn'), sl('w')] = g * I
P[sl('x'), sl('w')] = -I
if 'lam' in B and B['lam'][1] > B['lam'][0] and 'g' in B:
    m = B['lam'][1] - B['lam'][0]
    V[sl('lam'), sl('g')] = alpha * scale * np.eye(m)
    V[sl('w'), sl('x')] = (beta if beta is not None else alpha) * scale * I
else:
    V[sl('w'), sl('x')] = (beta if beta is not None else alpha) * scale * I
np.savez(sys.argv[2], P=P, V=V)
