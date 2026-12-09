import sys, json
import numpy as np
s = json.load(open(sys.argv[1]))
D = s['D']
b = dict((k['name'], k['start']) for k in s['blocks'])
d = s['d']; m = s['m']; n = s['n']
a = s['alpha']; be = s.get('beta', 1.0); g = s['gamma']
c = g if s['next_features'] == 'raw' else 1.0
f = float(n) if s['normalization'] == 'sum' else 1.0
P = np.zeros((D, D)); V = np.zeros((D, D))
P[b['r'], b['one']] = 1.0
for i in range(d):
    P[b['xn']+i, b['w']+i] = c
    P[b['x']+i, b['w']+i] = -1.0
for i in range(m):
    V[b['lam']+i, b['g']+i] = a * f
if s['algorithm'] == 'actor-critic':
    for i in range(d):
        V[b['w']+i, b['x']+i] = be * f
np.savez(sys.argv[2], P=P, V=V)
