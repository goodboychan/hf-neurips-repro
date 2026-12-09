import sys, json
import numpy as np

spec = json.load(open(sys.argv[1]))
D = spec['D']
d = spec['d']
m = spec['m']
n = spec['n']
alpha = spec['alpha']
beta = spec['beta']
gamma = spec['gamma']
blk = {b['name']: b['start'] for b in spec['blocks']}
xn = blk['xn']; x = blk['x']; r = blk['r']; lam = blk['lam']
one = blk['one']; w = blk['w']; g = blk['g']

P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)

fac = gamma if spec.get('next_features', 'discounted') == 'raw' else 1.0
for i in range(d):
    P[xn + i, w + i] = fac
    P[x + i, w + i] = -1.0
P[r, one] = 1.0

scale = float(n) if spec.get('normalization', 'mean') == 'sum' else 1.0
for k in range(m):
    V[lam + k, g + k] = alpha * scale
for i in range(d):
    V[w + i, x + i] = beta * scale

np.savez(sys.argv[2], P=P, V=V)
