import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path) as f:
        spec = json.load(f)
    block = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    identity = np.eye(spec['d'])

    # Each context-to-query score is the SARSA temporal difference.
    P[block['r'], block['one']] = 1
    P[block['x'], block['w']] = -identity
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[block['xn'], block['w']] = discount * identity

    # For a sum update, undo the layer's averaging of context values.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1
    V[block['w'], block['x']] = spec['alpha'] * scale * identity
    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
