import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = int(spec['D'])
    gamma = float(spec['gamma'])
    alpha = float(spec['alpha'])
    n = int(spec['n'])
    blk = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}
    r0, r1 = blk['r']
    xn0, xn1 = blk['xn']
    x0, x1 = blk['x']
    w0, w1 = blk['w']
    one0, one1 = blk['one']
    g = 1.0 if spec.get('next_features', 'raw') == 'discounted' else gamma
    scale = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    k = w1 - w0
    for i in range(r1 - r0):
        P[r0 + i, one0] = 1.0
    for i in range(k):
        P[xn0 + i, w0 + i] = g
        P[x0 + i, w0 + i] = -1.0
        V[w0 + i, x0 + i] = alpha * scale
    np.savez(out, P=P, V=V)

main()
