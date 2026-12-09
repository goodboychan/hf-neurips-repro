import json, sys
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']
b = {x['name']: slice(x['start'], x['stop']) for x in spec['blocks']}
d = b['x'].stop - b['x'].start
I = np.eye(d)
c = spec['gamma'] if spec.get('next_features') == 'raw' else 1.0
k = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
P = np.zeros((D, D)); V = np.zeros((D, D))
P[b['r'], b['one']] = 1.0
P[b['xn'], b['w']] = c * I
P[b['x'], b['w']] = -I
V[b['w'], b['x']] = spec['alpha'] * k * I
np.savez(sys.argv[2], P=P, V=V)
