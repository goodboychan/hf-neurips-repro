"""Partial knowledge: the construction with mean and sum swapped."""
import json, sys
import numpy as np
spec = json.load(open(sys.argv[1]))
D, n = spec['D'], spec['n']
rows = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
def eye(M, o, i, v):
    (a, b), (e, f) = rows[o], rows[i]
    M[a:b, e:f] = v * np.eye(b - a)
discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
c = float(n) if spec['normalization'] == 'mean' else 1.0
eye(P, 'x', 'w', -1.0)
eye(P, 'xn', 'w', discount)
P[rows['r'][0], rows['one'][0]] = 1.0
eye(V, 'w', 'x', (spec['beta'] if spec['algorithm'] != 'sarsa' else spec['alpha']) * c)
if spec['algorithm'] != 'sarsa':
    eye(V, 'lam', 'g', spec['alpha'] * c)
np.savez(sys.argv[2], P=P, V=V)
