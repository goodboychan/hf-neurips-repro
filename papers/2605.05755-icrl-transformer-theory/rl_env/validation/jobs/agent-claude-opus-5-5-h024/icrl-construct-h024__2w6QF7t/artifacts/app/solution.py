import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; n = spec['n']; a = spec['alpha']; g = spec['gamma']
b = {x['name']: slice(x['start'], x['stop']) for x in spec['blocks']}
P = np.zeros((D, D)); V = np.zeros((D, D))
d = b['w'].stop - b['w'].start
I = np.eye(d)
gx = 1.0 if spec.get('next_features') == 'discounted' else g
P[b['r'], b['one']] = 1.0
P[b['xn'], b['w']] = gx * I
P[b['x'], b['w']] = -I
scale = a * n if spec.get('normalization') == 'sum' else a
V[b['w'], b['x']] = scale * I
np.savez(sys.argv[2], P=P, V=V)
