import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    b = {block['name']: slice(block['start'], block['stop']) for block in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    I = np.eye(spec['d'])

    # Context-query bilinear score: r + (gamma*xn - x) dot w.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[b['r'], b['one']] = 1.0
    P[b['xn'], b['w']] = discount * I
    P[b['x'], b['w']] = -I

    # The layer already averages the score-weighted values.
    scale = 1.0 if spec['normalization'] == 'mean' else spec['n']
    V[b['lam'], b['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[b['w'], b['x']] = scale * spec['beta'] * I
    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
