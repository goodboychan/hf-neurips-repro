import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    block = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    I = np.eye(spec['d'])

    # Pair each transition with the query to obtain its TD error.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[block['r'], block['one']] = 1.0
    P[block['xn'], block['w']] = discount * I
    P[block['x'], block['w']] = -I

    # The layer already averages the score-weighted values over n.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[block['w'], block['x']] = spec['alpha'] * scale * I
    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
