import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as spec_file:
        spec = json.load(spec_file)

    blocks = {
        block['name']: np.arange(block['start'], block['stop'])
        for block in spec['blocks']
    }
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)

    # h_j.T @ P @ q = r_j + discount * (xn_j @ w) - x_j @ w.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[blocks['r'][0], blocks['one'][0]] = 1.0
    P[blocks['x'], blocks['w']] = -1.0
    P[blocks['xn'], blocks['w']] = discount

    # V @ h_j supplies the actor and critic update directions; V @ q is zero.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[blocks['lam'], blocks['g']] = scale * spec['alpha']
    V[blocks['w'], blocks['x']] = scale * spec['beta']

    with open(output_path, 'wb') as output_file:
        np.savez(output_file, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
