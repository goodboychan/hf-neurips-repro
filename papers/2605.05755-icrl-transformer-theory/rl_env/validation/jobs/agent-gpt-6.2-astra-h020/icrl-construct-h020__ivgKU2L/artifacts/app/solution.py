import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    b = {item['name']: slice(item['start'], item['stop']) for item in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)

    # Pair context features with query parameters to form the TD error.
    identity = np.eye(spec['d'])
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[b['r'], b['one']] = 1.0
    P[b['xn'], b['w']] = discount * identity
    P[b['x'], b['w']] = -identity

    # Compensate for the layer's averaging when the update uses a sum.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[b['lam'], b['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[b['w'], b['x']] = scale * spec['beta'] * identity

    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
