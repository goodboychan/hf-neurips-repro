import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    x, xn, w = (blocks[name] for name in ('x', 'xn', 'w'))
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    identity = np.eye(spec['d'], dtype=np.float64)

    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[blocks['r'], blocks['one']] = 1.0
    P[x, w] = -identity
    P[xn, w] = discount * identity

    # The layer always divides by n; cancel that factor only for sum updates.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[w, x] = (spec['alpha'] * scale) * identity

    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
