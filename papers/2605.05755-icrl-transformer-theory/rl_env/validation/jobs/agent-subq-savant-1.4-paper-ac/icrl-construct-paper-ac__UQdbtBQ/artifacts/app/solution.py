import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D, d, m, n = spec['D'], spec['d'], spec['m'], spec['n']
    rows = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    xs, xe = rows['x']
    xns, xne = rows['xn']
    rs, re = rows['r']
    gs, ge = rows['g']
    os_, oe = rows['one']
    ls, le = rows['lam']
    ws, we = rows['w']

    # S[a, q] = h_a^T P h_q = r_a + w . xn_a - w . x_a = delta_a
    P[rs:re, os_:oe] = 1.0
    P[xns:xne, ws:we] = np.eye(d)
    P[xs:xe, ws:we] = -np.eye(d)

    # (V h_a) in the parameter rows is alpha * g_a for lam and beta * x_a for w.
    V[ls:le, gs:ge] = spec['alpha'] * np.eye(m)
    V[ws:we, xs:xe] = spec['beta'] * np.eye(d)

    # Adapt to the stated general spec variants.
    if spec['next_features'] == 'raw':
        P[xns:xne, ws:we] *= spec['gamma']
    if spec['normalization'] == 'sum':
        V[ls:le, gs:ge] *= n
        V[ws:we, xs:xe] *= n

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
