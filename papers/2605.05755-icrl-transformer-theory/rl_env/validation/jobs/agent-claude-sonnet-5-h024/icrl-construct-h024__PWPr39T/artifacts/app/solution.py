import sys
import json
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    d = spec['d']
    m = spec['m']
    alpha = spec['alpha']
    gamma = spec['gamma']
    algo = spec['algorithm']
    next_features = spec['next_features']
    normalization = spec['normalization']
    beta = spec.get('beta', None)

    rows = {}
    for b in spec['blocks']:
        rows[b['name']] = (b['start'], b['stop'])

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # discount multiplier applied to xn . w term:
    #  - if next_features == 'raw', xn holds raw next features; the update multiplies by gamma
    #  - if next_features == 'discounted', xn already includes gamma; use as-is (multiplier 1)
    discount = gamma if next_features == 'raw' else 1.0

    # normalization constant c: sums are divided by n if 'mean', not divided if 'sum'
    c = 1.0 if normalization == 'sum' else 1.0 / n

    r_start, r_stop = rows['r']
    one_start, one_stop = rows['one']
    w_start, w_stop = rows['w']
    xn_start, xn_stop = rows['xn']
    x_start, x_stop = rows['x']

    # --- P matrix ---
    # r_row dotted with one (query) gives r_j contribution to delta_j
    P[r_start, one_start] = 1.0

    # xn rows dotted with w (query) gives discount * (w . xn_j)
    for i in range(d):
        P[xn_start + i, w_start + i] = discount

    # x rows dotted with w (query) gives -(w . x_j)
    for i in range(d):
        P[x_start + i, w_start + i] = -1.0

    # --- V matrix ---
    # w update uses x features, scaled by K_w = n * lr * c
    if algo == 'sarsa':
        lr_w = alpha
    else:
        lr_w = beta
    K_w = n * lr_w * c
    for i in range(d):
        V[w_start + i, x_start + i] = K_w

    if algo == 'actor-critic':
        lam_start, lam_stop = rows['lam']
        g_start, g_stop = rows['g']
        K_lam = n * alpha * c
        for i in range(m):
            V[lam_start + i, g_start + i] = K_lam

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))


if __name__ == '__main__':
    main()
