import json, sys
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    D = spec['D']; n = spec['n']
    B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    alpha = spec['alpha']; gamma = spec['gamma']
    beta = spec.get('beta', None)
    c = n if spec.get('normalization', 'mean') == 'sum' else 1.0
    gx = gamma if spec.get('next_features', 'raw') == 'raw' else 1.0
    P = np.zeros((D, D)); V = np.zeros((D, D))
    o = B['one'][0]; r = B['r'][0]
    P[r, o] = 1.0
    w0, w1 = B['w']; d = w1 - w0
    x0 = B['x'][0]; xn0 = B['xn'][0]
    for k in range(d):
        P[xn0 + k, w0 + k] += gx
        P[x0 + k, w0 + k] += -1.0
    wcoef = beta if (beta is not None and 'lam' in B) else alpha
    for k in range(d):
        V[w0 + k, x0 + k] = wcoef * c
    if 'lam' in B and 'g' in B:
        l0, l1 = B['lam']; g0 = B['g'][0]
        for k in range(l1 - l0):
            V[l0 + k, g0 + k] = alpha * c
    np.savez(sys.argv[2], P=P, V=V)

main()
