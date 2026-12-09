import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    starts = {block['name']: block['start'] for block in spec['blocks']}
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)

    i = np.arange(spec['d'])
    w = starts['w'] + i
    xn = starts['xn'] + i
    x = starts['x'] + i

    # h_j.T @ P @ h_query is the SARSA residual for transition j.
    P[starts['r'], starts['one']] = 1.0
    P[xn, w] = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[x, w] = -1.0

    # Compensate for the layer's 1/n prefactor for a sum update.
    scale = spec['alpha']
    if spec['normalization'] == 'sum':
        scale *= spec['n']
    V[w, x] = scale

    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
