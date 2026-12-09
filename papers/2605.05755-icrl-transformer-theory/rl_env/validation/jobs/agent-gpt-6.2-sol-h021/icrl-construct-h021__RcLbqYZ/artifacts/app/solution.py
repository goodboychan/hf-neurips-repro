import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    x, r, xn, w, one = (blocks[name] for name in ('x', 'r', 'xn', 'w', 'one'))
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    identity = np.eye(spec['d'], dtype=np.float64)

    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[x, w] = -identity
    P[xn, w] = discount * identity
    P[r, one] = 1.0

    scale = spec['alpha']
    if spec['normalization'] == 'sum':
        scale *= spec['n']
    V[w, x] = scale * identity

    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
