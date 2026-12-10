import sys
import json
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    r_start, r_stop = blocks['r']
    one_start, one_stop = blocks['one']
    w_start, w_stop = blocks['w']
    xn_start, xn_stop = blocks['xn']
    x_start, x_stop = blocks['x']

    d = w_stop - w_start
    norm = spec['normalization']

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # P construction:
    # We need H[:,j]^T @ P @ H[:,40] = delta_j = r_j + w.xn_j - w.x_j
    #
    # H[:,j] nonzero: r_j at r_start, xn_j at xn_start:xn_stop, x_j at x_start:x_stop
    # H[:,40] nonzero: 1 at one_start, w at w_start:w_stop
    #
    # r_j term: P[r_start, one_start] = 1
    P[r_start, one_start] = 1.0

    # xn_j term: P[xn_start:xn_stop, w_start:w_stop] = identity
    for i in range(d):
        P[xn_start + i, w_start + i] = 1.0

    # x_j term: P[x_start:x_stop, w_start:w_stop] = -identity
    for i in range(d):
        P[x_start + i, w_start + i] = -1.0

    # V construction:
    # col 40 of H @ (H^T @ P @ H) contains sum_j x_j*delta_j at rows x_start:x_stop
    # We want w rows of output col 40 to get alpha * sum_j delta_j * x_j
    # Layer divides by 1/n so V must compensate by factor n for 'sum' normalization
    if norm == 'sum':
        scale = alpha * n
    else:
        scale = alpha

    for i in range(d):
        V[w_start + i, x_start + i] = scale

    np.savez(out_path, P=P, V=V)
    print('Saved P and V of shape', D, 'x', D, 'to', out_path)

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
