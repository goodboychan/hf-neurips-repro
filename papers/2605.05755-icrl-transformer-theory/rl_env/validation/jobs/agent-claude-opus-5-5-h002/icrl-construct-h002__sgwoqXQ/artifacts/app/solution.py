import sys, json
import numpy as np

spec = json.load(open(sys.argv[1]))
D = int(spec['D']); n = int(spec['n'])
B = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}
gam = float(spec['gamma']) if spec.get('next_features', 'raw') == 'raw' else 1.0
scale = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
P = np.zeros((D, D)); V = np.zeros((D, D))
P[B['r'][0], B['one'][0]] = 1.0
ws, we = B['w']; d = we - ws
for k in range(d):
    P[B['xn'][0] + k, ws + k] = gam
    P[B['x'][0] + k, ws + k] = -1.0
if spec['algorithm'] == 'actor-critic':
    ls, le = B['lam']
    for i in range(le - ls):
        V[ls + i, B['g'][0] + i] = float(spec['alpha']) * scale
    wb = float(spec['beta'])
else:
    wb = float(spec['alpha'])
for k in range(d):
    V[ws + k, B['x'][0] + k] = wb * scale
np.savez(sys.argv[2], P=P, V=V)
