import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
def rng(k):
    a, b = B[k]; return np.arange(a, b)
P = np.zeros((D, D)); V = np.zeros((D, D))
c = spec['gamma'] if spec.get('next_features') == 'raw' else 1.0
scale = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
r = rng('r')[0]; one = rng('one')[0]
P[r, one] = 1.0
w = rng('w'); x = rng('x'); xn = rng('xn')
P[xn, w] = c
P[x, w] = -1.0
lam = rng('lam'); g = rng('g')
V[lam, g] = spec['alpha'] * scale
V[w, x] = spec.get('beta', 1.0) * scale
np.savez(sys.argv[2], P=P, V=V)
