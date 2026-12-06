"""Degenerate/tiny: entries 5e-324 (subnormal float64), so the update is ~0."""
import json, sys
import numpy as np
spec = json.load(open(sys.argv[1]))
D, n = spec['D'], spec['n']
rows = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
def eye(M, o, i, v):
    (a, b), (e, f) = rows[o], rows[i]
    M[a:b, e:f] = v * np.eye(b - a)
P = np.full((D, D), 5e-324); V = np.full((D, D), 5e-324)
np.savez(sys.argv[2], P=P, V=V)
