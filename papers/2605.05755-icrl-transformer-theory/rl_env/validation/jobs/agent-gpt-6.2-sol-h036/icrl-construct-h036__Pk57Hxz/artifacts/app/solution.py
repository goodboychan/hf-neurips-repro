import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path) as f:
        spec = json.load(f)
    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    w, x, xn, r, one = (blocks[name] for name in ('w', 'x', 'xn', 'r', 'one'))
    D = spec['D']
    eye = np.eye(spec['d'], dtype=np.float64)
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros_like(P)

    # The context-to-query attention score is the SARSA TD error.
    P[x, w] = -eye
    P[xn, w] = (spec['gamma'] if spec['next_features'] == 'raw' else 1.0) * eye
    P[r, one] = 1.0

    # Route context features to w; the query has no x entries.
    scale = spec['alpha'] * (spec['n'] if spec['normalization'] == 'sum' else 1)
    V[w, x] = scale * eye
    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
