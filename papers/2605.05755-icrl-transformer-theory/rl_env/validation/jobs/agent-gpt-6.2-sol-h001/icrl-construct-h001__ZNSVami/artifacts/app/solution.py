import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    block = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    eye = np.eye(spec['d'], dtype=np.float64)

    # For context h_j and query q, h_j.T @ P @ q is the TD error.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[block['r'], block['one']] = 1.0
    P[block['xn'], block['w']] = discount * eye
    P[block['x'], block['w']] = -eye

    # The layer divides by n, so cancel that factor only for sum updates.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[block['lam'], block['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[block['w'], block['x']] = scale * spec['beta'] * eye

    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
