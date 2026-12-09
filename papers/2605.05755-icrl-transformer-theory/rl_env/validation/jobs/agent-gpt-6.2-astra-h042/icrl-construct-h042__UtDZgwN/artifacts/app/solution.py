import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path) as f:
        spec = json.load(f)
    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    x, xn, w = (blocks[name] for name in ('x', 'xn', 'w'))
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    eye = np.eye(spec['d'])

    # The context-query score is the temporal-difference error.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[xn, w] = discount * eye
    P[x, w] = -eye
    P[blocks['r'], blocks['one']] = 1.0

    # Undo attention averaging when the update calls for a sum.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1
    V[w, x] = (spec['alpha'] * scale) * eye
    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
