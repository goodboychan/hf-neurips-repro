import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    rows = {
        b['name']: np.arange(b['start'], b['stop'])
        for b in spec['blocks']
    }
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)

    # For a context column h_j and query q, h_j.T @ P @ q is delta_j.
    P[rows['r'], rows['one']] = 1.0
    P[rows['x'], rows['w']] = -1.0
    P[rows['xn'], rows['w']] = (
        spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    )

    # The layer divides by n, so cancel that factor for a sum update.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[rows['lam'], rows['g']] = scale * spec['alpha']
    V[rows['w'], rows['x']] = scale * spec['beta']

    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
