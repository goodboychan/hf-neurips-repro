import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    rows = {
        block['name']: np.arange(block['start'], block['stop'])
        for block in spec['blocks']
    }
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)

    # The context-to-query attention score is the TD error.
    P[rows['r'], rows['one']] = 1.0
    P[rows['xn'], rows['w']] = (
        spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    )
    P[rows['x'], rows['w']] = -1.0

    # The layer always divides by n; cancel that only for sum normalization.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[rows['lam'], rows['g']] = scale * spec['alpha']
    V[rows['w'], rows['x']] = scale * spec['beta']

    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
