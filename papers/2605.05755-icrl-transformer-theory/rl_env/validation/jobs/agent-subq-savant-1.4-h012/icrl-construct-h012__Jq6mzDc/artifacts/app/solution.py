import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, 'r', encoding='utf-8') as f:
        spec = json.load(f)

    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    beta = float(spec['beta'])
    blocks = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}

    w0, w1 = blocks['w']
    x0, x1 = blocks['x']
    xn0, xn1 = blocks['xn']
    r0, _ = blocks['r']
    one0, _ = blocks['one']
    g0, g1 = blocks['g']
    lam0, lam1 = blocks['lam']

    P = np.zeros((D, D), dtype=np.float32)
    V = np.zeros((D, D), dtype=np.float32)

    # p = P q is -w on x rows, +w on xn rows, and +1 on the reward row.
    # Therefore (H^T p)_j = r_j + w . xn_j - w . x_j = delta_j.
    dw = min(w1 - w0, x1 - x0, xn1 - xn0)
    P[x0:x0 + dw, w0:w0 + dw] = -np.eye(dw, dtype=np.float32)
    P[xn0:xn0 + dw, w0:w0 + dw] = np.eye(dw, dtype=np.float32)
    P[r0, one0] = 1.0

    # For a lam row, row_i(V) H is n*alpha*g_j[i] on context columns.
    m = min(g1 - g0, lam1 - lam0)
    V[lam0:lam0 + m, g0:g0 + m] = n * alpha * np.eye(m, dtype=np.float32)

    # For a w row, row_i(V) H is n*beta*x_j[i] on context columns.
    V[w0:w0 + dw, x0:x0 + dw] = n * beta * np.eye(dw, dtype=np.float32)

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
