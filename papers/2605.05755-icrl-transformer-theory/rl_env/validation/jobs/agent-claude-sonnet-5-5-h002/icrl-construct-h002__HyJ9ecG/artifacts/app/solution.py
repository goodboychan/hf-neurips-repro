import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
b = {x['name']: x['start'] for x in spec['blocks']}
d = spec['d']; m = spec['m']
g = spec['gamma']; al = spec['alpha']; be = spec.get('beta', al)
alg = spec['algorithm']
scale = 1.0 if spec['normalization'] == 'mean' else float(n)
P = np.zeros((D, D)); V = np.zeros((D, D))
P[b['r'], b['one']] = 1.0
gm = g if spec['next_features'] == 'raw' else 1.0
for i in range(d):
    P[b['xn']+i, b['w']+i] = gm
    P[b['x']+i, b['w']+i] = -1.0
for i in range(m):
    V[b['lam']+i, b['g']+i] = al * scale
if alg == 'actor-critic':
    for i in range(d):
        V[b['w']+i, b['x']+i] = be * scale
np.savez(sys.argv[2], P=P, V=V)
