import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    x, xn, r, one, w = (blocks[name] for name in ('x', 'xn', 'r', 'one', 'w'))
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    identity = np.eye(spec['d'], dtype=np.float64)

    # The context-query score is the temporal-difference residual.
    next_scale = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[r, one] = 1.0
    P[x, w] = -identity
    P[xn, w] = next_scale * identity

    # The layer already divides the accumulated correction by n.
    scale = spec['alpha'] * (spec['n'] if spec['normalization'] == 'sum' else 1)
    V[w, x] = scale * identity

    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
