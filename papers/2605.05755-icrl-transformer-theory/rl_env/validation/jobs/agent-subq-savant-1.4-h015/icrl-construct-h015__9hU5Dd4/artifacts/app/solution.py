import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    xs, xe = blocks['x']
    ns, ne = blocks['xn']
    ws, we = blocks['w']
    os, oe = blocks['one']
    rs, re = blocks['r']
    d = xe - xs

    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    c = 1.0 / n if spec['normalization'] == 'mean' else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    P[rs, os] = 1.0
    for a in range(d):
        P[xs + a, ws + a] = -1.0
        P[ns + a, ws + a] = discount
        V[ws + a, xs + a] = alpha * n * c

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
