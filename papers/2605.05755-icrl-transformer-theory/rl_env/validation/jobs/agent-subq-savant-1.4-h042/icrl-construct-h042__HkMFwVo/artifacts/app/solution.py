import json
import sys

import numpy as np


def block(spec, name):
    for item in spec['blocks']:
        if item['name'] == name:
            return item['start'], item['stop']
    raise ValueError('missing block: ' + name)


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = int(spec['D'])
    n = int(spec['n'])
    xn0, xn1 = block(spec, 'xn')
    w0, w1 = block(spec, 'w')
    r0, r1 = block(spec, 'r')
    one0, one1 = block(spec, 'one')
    x0, x1 = block(spec, 'x')

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    discount = float(spec['gamma']) if spec['next_features'] == 'raw' else 1.0

    # Pq has 1 in the reward row, discount*w in the xn rows, and -w in the x rows.
    P[r0:r1, one0:one1] = np.eye(r1 - r0, one1 - one0)
    P[xn0:xn1, w0:w1] = discount * np.eye(xn1 - xn0, w1 - w0)
    P[x0:x1, w0:w1] = -np.eye(x1 - x0, w1 - w0)

    # For each context column, V maps its x block to n*alpha*c times the w block,
    # where c is 1/n for mean normalization and 1 for sum normalization.
    c = 1.0 / n if spec['normalization'] == 'mean' else 1.0
    V[w0:w1, x0:x1] = float(spec['alpha']) * c * n * np.eye(w1 - w0, x1 - x0)

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
