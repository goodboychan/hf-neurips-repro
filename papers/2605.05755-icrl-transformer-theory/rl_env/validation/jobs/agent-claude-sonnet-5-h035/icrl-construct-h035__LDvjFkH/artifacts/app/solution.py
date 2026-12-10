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
    next_features = spec['next_features']
    normalization = spec['normalization']

    rows = {}
    for b in spec['blocks']:
        rows[b['name']] = (b['start'], b['stop'])

    r_s, r_e = rows['r']
    xn_s, xn_e = rows['xn']
    x_s, x_e = rows['x']
    w_s, w_e = rows['w']
    one_s, one_e = rows['one']

    d = x_e - x_s
    assert xn_e - xn_s == d
    assert w_e - w_s == d

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    discount = gamma if next_features == 'raw' else 1.0
    c = 1.0 / n if normalization == 'mean' else 1.0
    scale = alpha * c * n  # cancels the layer's built-in 1/n factor appropriately

    I_d = np.eye(d, dtype=np.float64)

    # P: h_k^T P h_q = delta_k for context columns k, and 0 for the query column itself.
    P[r_s:r_e, one_s:one_e] = 1.0
    P[xn_s:xn_e, w_s:w_e] = discount * I_d
    P[x_s:x_e, w_s:w_e] = -I_d
    # (P[w,w], P[w,one], P[one,w], P[one,one] left at 0 to avoid query self-interaction)

    # V: projects (sum_k delta_k * x_k) into the w rows, scaled to cancel / match layer's 1/n.
    V[w_s:w_e, x_s:x_e] = scale * I_d

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
