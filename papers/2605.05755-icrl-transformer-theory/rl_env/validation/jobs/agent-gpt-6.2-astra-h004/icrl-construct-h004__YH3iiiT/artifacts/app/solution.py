import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    b = {v['name']: slice(v['start'], v['stop']) for v in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    I = np.eye(spec['d'])

    # Each context-query score is the SARSA temporal difference.
    P[b['r'], b['one']] = 1
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[b['xn'], b['w']] = discount * I
    P[b['x'], b['w']] = -I

    # The layer already averages values; undo that only for a sum update.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1
    V[b['w'], b['x']] = spec['alpha'] * scale * I
    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
