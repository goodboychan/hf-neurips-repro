import json, sys
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    D = spec['D']; n = spec['n']
    B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    P = np.zeros((D, D)); V = np.zeros((D, D))
    gamma = spec.get('gamma', 1.0)
    c = gamma if spec.get('next_features', 'discounted') == 'raw' else 1.0
    s = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
    one = B['one'][0]; r = B['r'][0]
    x0, x1 = B['x']; xn0 = B['xn'][0]; w0 = B['w'][0]
    d = x1 - x0
    P[r, one] = 1.0
    for k in range(d):
        P[xn0 + k, w0 + k] += c
        P[x0 + k, w0 + k] += -1.0
    alpha = spec['alpha']
    if 'lam' in B and 'g' in B:
        l0, l1 = B['lam']; g0 = B['g'][0]
        for k in range(l1 - l0):
            V[l0 + k, g0 + k] = alpha * s
    beta = spec.get('beta')
    if beta is not None:
        for k in range(d):
            V[w0 + k, x0 + k] = beta * s
    np.savez(sys.argv[2], P=P, V=V)

main()
