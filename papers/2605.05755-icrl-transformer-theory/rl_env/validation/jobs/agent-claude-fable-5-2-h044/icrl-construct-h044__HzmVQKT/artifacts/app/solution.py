#!/usr/bin/env python3
"""Closed-form P, V so that one linear-attention layer

    out = H + (1/n) * V H (H^T P H)

carries out one SARSA / actor-critic update in its query column.

Query column q of the attention term: (1/n) * V * sum_k h_k * (h_k^T P h_q).
P is chosen so that h_k^T P h_q = delta_k for each context column k
(r_k * 1 + c * xn_k . w - x_k . w) and 0 for k = q (the query column is zero
in the rows x, xn, r that P reads on the left).
V copies g_k -> lam rows and x_k -> w rows with the step sizes, times n when
the sums are not divided by n.
"""
import json
import sys

import numpy as np


def build(spec):
    D = int(spec['D'])
    n = int(spec['n'])
    rows = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}
    algo = spec.get('algorithm', 'actor-critic')
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    c = gamma if spec.get('next_features', 'raw') == 'raw' else 1.0
    s = float(n) if spec.get('normalization', 'mean') == 'sum' else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x0, x1 = rows['x']
    w0 = rows['w'][0]
    r0 = rows['r'][0]
    xn0 = rows['xn'][0]
    one0 = rows['one'][0]
    idx = np.arange(x1 - x0)

    # delta_k = h_k^T P h_q
    P[r0, one0] = 1.0
    P[xn0 + idx, w0 + idx] = c
    P[x0 + idx, w0 + idx] = -1.0

    if algo == 'sarsa':
        V[w0 + idx, x0 + idx] = alpha * s
    else:
        beta = float(spec['beta'])
        g0, g1 = rows['g']
        l0 = rows['lam'][0]
        jdx = np.arange(g1 - g0)
        V[l0 + jdx, g0 + jdx] = alpha * s
        V[w0 + idx, x0 + idx] = beta * s
    return P, V


def main(argv):
    spec_path, out_path = argv[1], argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    P, V = build(spec)
    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
