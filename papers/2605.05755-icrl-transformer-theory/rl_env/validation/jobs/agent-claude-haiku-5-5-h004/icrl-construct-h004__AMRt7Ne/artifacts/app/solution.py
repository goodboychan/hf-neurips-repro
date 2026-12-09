import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    blocks = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}
    rs, _ = blocks['r']
    xn0, xn1 = blocks['xn']
    x0, x1 = blocks['x']
    one0, _ = blocks['one']
    w0, w1 = blocks['w']
    d = w1 - w0
    g = 1.0 if spec['next_features'] == 'discounted' else gamma
    n_norm = n if spec['normalization'] == 'mean' else 1
    c = alpha * n / n_norm
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    P[rs, one0] = c
    for k in range(d):
        P[xn0 + k, w0 + k] = c * g
        P[x0 + k, w0 + k] = -c
        V[w0 + k, x0 + k] = 1.0
    np.savez(out, P=P, V=V)

main()
