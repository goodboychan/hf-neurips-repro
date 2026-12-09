import sys, json
import numpy as np
spec = json.load(open(sys.argv[1]))
D = spec['D']; a = spec['alpha']; g = spec['gamma']; n = spec['n']
B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
d = spec['d']
I = np.eye(d)
P = np.zeros((D, D)); V = np.zeros((D, D))
xs, xe = B['x']; ns, ne = B['xn']; ws, we = B['w']; r = B['r'][0]; o = B['one'][0]
c = 1.0 if spec['next_features'] == 'discounted' else g
P[r, o] = 1.0
P[ns:ne, ws:we] = c * I
P[xs:xe, ws:we] = -I
scale = 1.0 if spec['normalization'] == 'mean' else float(n)
V[ws:we, xs:xe] = a * scale * I
np.savez(sys.argv[2], P=P, V=V)
