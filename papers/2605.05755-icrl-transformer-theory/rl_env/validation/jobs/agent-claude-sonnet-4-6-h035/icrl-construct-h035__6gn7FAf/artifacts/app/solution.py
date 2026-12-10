import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    alpha = spec['alpha']
    gamma = spec['gamma']
    n = spec['n']
    next_features = spec['next_features']
    normalization = spec['normalization']

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    r_s, r_e = blocks['r']
    xn_s, xn_e = blocks['xn']
    x_s, x_e = blocks['x']
    w_s, w_e = blocks['w']
    one_s, one_e = blocks['one']

    d = x_e - x_s

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # H[:,j].T @ P @ H[:,n] should equal delta_j
    # delta_j = r_j + gamma*(w.xn_j) - (w.x_j)
    # H[:,n] has w at rows w_s:w_e, 1 at row one_s
    # H[:,j] has r_j at row r_s, xn_j at rows xn_s:xn_e, x_j at rows x_s:x_e
    #
    # r_j term: need P[r_s, one_s] = 1
    P[r_s, one_s] = 1.0

    # gamma*(w.xn_j) term: need P[xn_s:xn_e, w_s:w_e] = gamma_factor * I
    gamma_factor = gamma if next_features == 'raw' else 1.0
    for i in range(d):
        P[xn_s + i, w_s + i] = gamma_factor

    # -(w.x_j) term: need P[x_s:x_e, w_s:w_e] = -I
    for i in range(d):
        P[x_s + i, w_s + i] = -1.0

    # V maps x_j block to w block with factor alpha
    # out update at query = (1/n)*V @ sum_j H[:,j]*delta_j
    # want rows w_s:w_e = alpha*(1/n)*sum_j delta_j*x_j
    # so V[w_s:w_e, x_s:x_e] = alpha * I
    # normalization='mean' means layer already has 1/n factor
    norm_factor = 1.0 if normalization == 'mean' else 1.0 / n
    for i in range(d):
        V[w_s + i, x_s + i] = alpha * norm_factor

    np.savez(out_path, P=P, V=V)
    print("Saved P and V of shape ({},{}) to {}".format(D, D, out_path))

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
