import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path) as f:
        spec = json.load(f)
    b = {v['name']: slice(v['start'], v['stop']) for v in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)
    I = np.eye(spec['d'])

    # Context-query scores are SARSA TD errors.
    P[b['r'], b['one']] = 1.0
    P[b['x'], b['w']] = -I
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[b['xn'], b['w']] = discount * I

    # Cancel the layer's 1/n for a sum update, retain it for a mean.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1
    V[b['w'], b['x']] = (scale * spec['alpha']) * I
    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
