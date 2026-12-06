"""Structure-only guess: P maps every data row to every query row, V copies x into w with the spec's step size (no signs, no discount)."""
import json, sys
import numpy as np
spec = json.load(open(sys.argv[1]))
D, n = spec['D'], spec['n']
rows = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
def eye(M, o, i, v):
    (a, b), (e, f) = rows[o], rows[i]
    M[a:b, e:f] = v * np.eye(b - a)
for a in ('x', 'xn', 'r'):
    s, e = rows[a]
    P[s:e, rows['w'][0]:rows['w'][1]] = 1.0 / D
eye(V, 'w', 'x', spec.get('beta', spec['alpha']))
np.savez(sys.argv[2], P=P, V=V)
