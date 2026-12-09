import json
import sys

import numpy as np


def main():
    spec_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(spec_path, 'r') as f:
        spec = json.load(f)

    rows = {}
    for block in spec['blocks']:
        rows[block['name']] = slice(block['start'], block['stop'])

    D = spec['D']
    d = spec['d']
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    one = rows['one']
    x = rows['x']
    xn = rows['xn']
    r = rows['r']
    w = rows['w']

    # (H^T P H)[j, query] = r_j + w . xn_j - w . x_j = delta_j
    P[r, one] = 1.0
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[xn, w] = discount * np.eye(d)
    P[x, w] = -np.eye(d)

    # (V H)[w rows, j] = alpha * x_j, with an extra n for sum normalization
    scale = spec['alpha']
    if spec['normalization'] == 'sum':
        scale *= spec['n']
    V[w, x] = scale * np.eye(d)

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
