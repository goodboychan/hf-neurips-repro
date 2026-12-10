import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    beta = spec['beta']
    gamma = spec['gamma']
    next_features = spec['next_features']
    normalization = spec['normalization']

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    lam_s, lam_e = blocks['lam']
    x_s,   x_e   = blocks['x']
    one_s, one_e = blocks['one']
    r_s,   r_e   = blocks['r']
    g_s,   g_e   = blocks['g']
    w_s,   w_e   = blocks['w']
    xn_s,  xn_e  = blocks['xn']

    d = x_e - x_s
    m = g_e - g_s

    gamma_xn = gamma if next_features == 'raw' else 1.0
    norm_factor = 1.0 if normalization == 'mean' else float(n)

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # Design P so that h_j^T * P * h_20 = delta_j
    # delta_j = r_j + gamma*(w . xn_j) - w . x_j
    # h_20 nonzero at: lam_s:lam_e, one_s, w_s:w_e
    # h_j nonzero at: x_s:x_e, r_s, g_s:g_e, xn_s:xn_e
    #
    # (P * h_20)[r_s] = 1  =>  P[r_s, one_s] = 1
    # (P * h_20)[xn_s+k] = gamma_xn * w[k]  =>  P[xn_s+k, w_s+k] = gamma_xn
    # (P * h_20)[x_s+k] = -w[k]  =>  P[x_s+k, w_s+k] = -1

    P[r_s, one_s] = 1.0
    for k in range(d):
        P[xn_s + k, w_s + k] = gamma_xn
        P[x_s + k, w_s + k] = -1.0

    # Design V so that V * (delta_j * h_j) gives the right increments
    # lam update: alpha * norm_factor * delta_j * g_j  (g at g_s:g_e)
    # w update:   beta  * norm_factor * delta_j * x_j  (x at x_s:x_e)

    for k in range(m):
        V[lam_s + k, g_s + k] = alpha * norm_factor
    for k in range(d):
        V[w_s + k, x_s + k] = beta * norm_factor

    np.savez(out_path, P=P, V=V)
    print('Saved P and V to', out_path)

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
