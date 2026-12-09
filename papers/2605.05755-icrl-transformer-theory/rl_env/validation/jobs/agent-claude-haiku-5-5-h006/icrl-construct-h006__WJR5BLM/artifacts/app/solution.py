import sys, json
import numpy as np

spec = json.load(open(sys.argv[1]))
D = spec['D']
n = spec['n']
alpha = spec['alpha']
beta = spec['beta']
gamma = spec['gamma']
blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
xs, xe = blocks['x']
os_, oe = blocks['one']
ns, ne = blocks['xn']
ls, le = blocks['lam']
rs, re_ = blocks['r']
ws, we = blocks['w']
gs, ge = blocks['g']
d = xe - xs
m = le - ls
gn = gamma if spec['next_features'] == 'raw' else 1.0
sc = 1.0 if spec['normalization'] == 'mean' else float(n)

P = np.zeros((D, D))
V = np.zeros((D, D))
P[rs, os_] = 1.0
for i in range(d):
    P[ns + i, ws + i] = gn
    P[xs + i, ws + i] = -1.0
for k in range(m):
    V[ls + k, gs + k] = alpha * sc
for i in range(d):
    V[ws + i, xs + i] = beta * sc

np.savez(sys.argv[2], P=P, V=V)
