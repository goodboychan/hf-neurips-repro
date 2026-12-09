import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    x, xn, r, one, w = (blocks[name] for name in ('x', 'xn', 'r', 'one', 'w'))
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    eye = np.eye(spec['d'])

    # Context-query scores are the temporal-difference errors.
    P[x, w] = -eye
    P[xn, w] = (spec['gamma'] if spec['next_features'] == 'raw' else 1.0) * eye
    P[r, one] = 1.0

    # The layer already averages over transitions.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[w, x] = (spec['alpha'] * scale) * eye
    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
