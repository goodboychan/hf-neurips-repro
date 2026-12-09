import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, 'r') as f:
        spec = json.load(f)

    D = int(spec['D'])
    blocks = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}

    def sl(name):
        start, stop = blocks[name]
        return slice(start, stop)

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    xn = sl('xn')
    x = sl('x')
    r = sl('r')
    one = sl('one')
    w = sl('w')
    lam = sl('lam')
    g = sl('g')

    d_xn = blocks['xn'][1] - blocks['xn'][0]
    d_x = blocks['x'][1] - blocks['x'][0]
    d_lam = blocks['lam'][1] - blocks['lam'][0]
    d_w = blocks['w'][1] - blocks['w'][0]

    # For each context column j, make the coefficient
    # c_j = C[:, j]^T P q equal to r_j + w·xn_j - w·x_j.
    P[xn, w] = np.eye(d_xn)
    P[x, w] = -np.eye(d_x)
    P[r, one] = 1.0

    # z = sum_j c_j C[:, j]. Copy its g-block into lam with alpha
    # and its x-block into w with beta. The layer supplies the 1/n.
    V[lam, g] = float(spec['alpha']) * np.eye(d_lam)
    V[w, x] = float(spec['beta']) * np.eye(d_w)

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
