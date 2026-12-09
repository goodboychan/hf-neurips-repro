import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as stream:
        spec = json.load(stream)
    block = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    identity = np.eye(spec['d'])

    # Context-to-query score: r_j + (discounted next feature - x_j) dot w.
    P[block['r'], block['one']] = 1.0
    P[block['x'], block['w']] = -identity
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[block['xn'], block['w']] = discount * identity

    # The layer already divides the accumulated values by n.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[block['w'], block['x']] = spec['alpha'] * scale * identity
    with open(out_path, 'wb') as stream:
        np.savez(stream, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
