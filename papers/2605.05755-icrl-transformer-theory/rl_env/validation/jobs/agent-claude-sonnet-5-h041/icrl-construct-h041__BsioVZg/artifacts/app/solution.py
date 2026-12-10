import sys, json
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    gamma = spec['gamma']
    algorithm = spec['algorithm']
    next_features = spec['next_features']
    normalization = spec['normalization']
    beta = spec.get('beta', 0.0)

    rows = {}
    for b in spec['blocks']:
        rows[b['name']] = (b['start'], b['stop'])

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    w_start, w_stop = rows['w']
    x_start, x_stop = rows['x']
    xn_start, xn_stop = rows['xn']
    r_start, r_stop = rows['r']
    one_start, one_stop = rows['one']
    d = w_stop - w_start

    discount = gamma if next_features == 'raw' else 1.0
    c = float(n) if normalization == 'sum' else 1.0

    # q_r = 1  (P row = r-block row, column = one-block column)
    P[r_start, one_start] = 1.0
    # q_xn = discount * w
    P[xn_start:xn_stop, w_start:w_stop] = discount * np.eye(d)
    # q_x = -w
    P[x_start:x_stop, w_start:w_stop] = -1.0 * np.eye(d)

    # V: w-row update uses x-block of z
    w_coef = (beta if algorithm == 'actor-critic' else alpha) * c
    V[w_start:w_stop, x_start:x_stop] = w_coef * np.eye(d)

    if algorithm == 'actor-critic':
        lam_start, lam_stop = rows['lam']
        g_start, g_stop = rows['g']
        m = lam_stop - lam_start
        V[lam_start:lam_stop, g_start:g_stop] = alpha * c * np.eye(m)

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))


if __name__ == '__main__':
    main()
