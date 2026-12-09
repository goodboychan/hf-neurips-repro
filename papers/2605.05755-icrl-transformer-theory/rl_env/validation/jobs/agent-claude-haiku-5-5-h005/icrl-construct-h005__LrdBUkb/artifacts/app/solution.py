import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = spec['D']
    n = spec['n']
    d = spec['d']
    m = spec['m']
    alpha = spec['alpha']
    beta = spec['beta']
    gamma = spec['gamma']
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    one = blocks['one'][0]
    lam = blocks['lam'][0]
    w = blocks['w'][0]
    xn = blocks['xn'][0]
    x = blocks['x'][0]
    g = blocks['g'][0]
    r = blocks['r'][0]
    nf = spec.get('next_features', 'raw')
    gam = gamma if nf == 'raw' else 1.0
    P = np.zeros((D, D))
    V = np.zeros((D, D))
    # M[j,5] = r_j + gam*w.xn_j - w.x_j = delta_j
    P[r, one] = 1.0
    for k in range(d):
        P[xn + k, w + k] = gam
        P[x + k, w + k] = -1.0
    # lam update: sum_j delta_j * g_j (all m entries)
    for i in range(m):
        V[lam + i, g + i] = alpha
    # w update: sum_j delta_j * x_j
    for k in range(d):
        V[w + k, x + k] = beta
    np.savez(out, P=P, V=V)

if __name__ == '__main__':
    main()
