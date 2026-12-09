import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    D = spec['D']; n = spec['n']
    B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    gamma = spec.get('gamma', 1.0)
    g_fac = 1.0 if spec.get('next_features', 'discounted') == 'discounted' else gamma
    c = float(n) if spec.get('normalization', 'mean') == 'sum' else 1.0
    P = np.zeros((D, D)); V = np.zeros((D, D))
    w0, w1 = B['w']; x0, x1 = B['x']; xn0, xn1 = B['xn']
    d = w1 - w0
    P[B['r'][0], B['one'][0]] = 1.0
    for i in range(d):
        P[xn0 + i, w0 + i] += g_fac
        P[x0 + i, w0 + i] += -1.0
    alpha = spec['alpha']
    if spec.get('algorithm') == 'actor-critic':
        beta = spec['beta']
        l0, l1 = B['lam']; g0, g1 = B['g']
        for i in range(l1 - l0):
            V[l0 + i, g0 + i] = alpha * c
        for i in range(d):
            V[w0 + i, x0 + i] = beta * c
    else:
        for i in range(d):
            V[w0 + i, x0 + i] = alpha * c
    np.savez(sys.argv[2], P=P, V=V)

if __name__ == '__main__':
    main()
