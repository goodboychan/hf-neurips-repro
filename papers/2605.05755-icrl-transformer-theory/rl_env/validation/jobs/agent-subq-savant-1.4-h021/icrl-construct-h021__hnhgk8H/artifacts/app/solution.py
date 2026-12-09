import json
import sys

import numpy as np


def main():
    with open(sys.argv[1], 'r') as f:
        spec = json.load(f)

    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    blocks = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}

    xs, xe = blocks['x']
    xns, xne = blocks['xn']
    rs, re = blocks['r']
    ws, we = blocks['w']
    os, oe = blocks['one']

    c = 1.0 / n if spec['normalization'] == 'mean' else 1.0
    discount = gamma if spec['next_features'] == 'raw' else 1.0
    coef = n * alpha * c

    d = xe - xs
    assert xne - xns == d and we - ws == d

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # delta_j = r_j + discount * (w . xn_j) - (w . x_j)
    P[rs:re, os:oe] = coef
    P[xs:xe, ws:we] = -coef * np.eye(d)
    P[xns:xne, ws:we] = coef * discount * np.eye(d)

    # Select the x block when multiplying by H on the left.
    V[ws:we, xs:xe] = np.eye(d)

    np.savez(sys.argv[2], P=P, V=V)


if __name__ == '__main__':
    main()
