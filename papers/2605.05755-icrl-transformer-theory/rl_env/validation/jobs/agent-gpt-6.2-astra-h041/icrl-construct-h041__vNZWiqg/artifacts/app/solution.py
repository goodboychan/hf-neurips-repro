import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    b = {v['name']: slice(v['start'], v['stop']) for v in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    eye = np.eye(spec['d'])

    # P q places the TD-error coefficients on the context feature rows.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[b['xn'], b['w']] = discount * eye
    P[b['x'], b['w']] = -eye
    P[b['r'], b['one']] = 1.0

    # Cancel the layer's division by n when the update calls for a sum.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[b['lam'], b['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[b['w'], b['x']] = scale * spec['beta'] * eye
    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
