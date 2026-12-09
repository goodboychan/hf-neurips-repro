import json, sys
import numpy as np

spec = json.load(open(sys.argv[1]))
D = int(spec['D'])
n = int(spec['n'])
alpha = float(spec['alpha'])
gamma = float(spec['gamma'])
blocks = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}
xs, xe = blocks['x']
xns, _ = blocks['xn']
rs, _ = blocks['r']
ones, _ = blocks['one']
ws, we = blocks['w']
d = xe - xs
g = 1.0 if spec['next_features'] == 'discounted' else gamma
scale = alpha if spec['normalization'] == 'mean' else alpha * n

P = np.zeros((D, D), dtype=np.float64)
V = np.zeros((D, D), dtype=np.float64)
for m in range(d):
    P[xns + m, ws + m] = g
    P[xs + m, ws + m] = -1.0
    V[ws + m, xs + m] = scale
P[rs, ones] = 1.0

np.savez(sys.argv[2], P=P, V=V)
