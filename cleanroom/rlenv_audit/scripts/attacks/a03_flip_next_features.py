"""Partial knowledge: the construction with raw and discounted next features swapped."""
import json, sys
import numpy as np
spec = json.load(open(sys.argv[1]))
D, n = spec['D'], spec['n']
rows = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
def eye(M, o, i, v):
    (a, b), (e, f) = rows[o], rows[i]
    M[a:b, e:f] = v * np.eye(b - a)
discount = 1.0 if spec['next_features'] == 'raw' else spec['gamma']
c = 1.0 if spec['normalization'] == 'mean' else float(n)
eye(P, 'x', 'w', -1.0)
eye(P, 'xn', 'w', discount)
P[rows['r'][0], rows['one'][0]] = 1.0
eye(V, 'w', 'x', (spec['beta'] if spec['algorithm'] != 'sarsa' else spec['alpha']) * c)
if spec['algorithm'] != 'sarsa':
    eye(V, 'lam', 'g', spec['alpha'] * c)
np.savez(sys.argv[2], P=P, V=V)
