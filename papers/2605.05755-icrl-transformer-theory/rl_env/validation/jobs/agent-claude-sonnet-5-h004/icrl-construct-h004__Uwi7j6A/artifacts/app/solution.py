import sys
import json
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    gamma = spec['gamma']
    normalization = spec['normalization']
    next_features = spec['next_features']
    algorithm = spec['algorithm']

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    r_s, r_e = blocks['r']
    xn_s, xn_e = blocks['xn']
    x_s, x_e = blocks['x']
    one_s, one_e = blocks['one']
    w_s, w_e = blocks['w']

    d = x_e - x_s
    assert xn_e - xn_s == d
    assert w_e - w_s == d

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # discount factor applied to xn in delta_j:
    # if next_features == 'raw', xn holds raw next features and delta uses gamma * (w . xn_j)
    # if next_features == 'discounted', xn already includes gamma, delta uses (w . xn_j) directly
    disc = gamma if next_features == 'raw' else 1.0

    idx = np.arange(d)

    # P encodes delta_j = r_j + disc*(w . xn_j) - (w . x_j) via h_j^T P h_q
    P[r_s, one_s] = 1.0
    P[xn_s + idx, w_s + idx] = disc
    P[x_s + idx, w_s + idx] = -1.0

    # scale factor to compensate the layer's built-in division by n, and for
    # normalization == 'sum' (where the classical update does NOT divide by n)
    c_sum = (normalization == 'sum')

    scale_w = alpha * (n if c_sum else 1.0)
    V[w_s + idx, x_s + idx] = scale_w

    if algorithm == 'actor-critic':
        beta = spec['beta']
        g_s, g_e = blocks['g']
        lam_s, lam_e = blocks['lam']
        m = g_e - g_s
        idxm = np.arange(m)
        scale_lam = alpha * (n if c_sum else 1.0)
        scale_w2 = beta * (n if c_sum else 1.0)
        V[lam_s + idxm, g_s + idxm] = scale_lam
        V[w_s + idx, x_s + idx] = scale_w2

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
