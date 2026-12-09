import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path, encoding='utf-8') as file:
        spec = json.load(file)
    rows = {block['name']: slice(block['start'], block['stop'])
            for block in spec['blocks']}
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    identity = np.eye(spec['d'])

    # For a context column h and query q, h.T @ P @ q is the TD error.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[rows['r'], rows['one']] = 1.0
    P[rows['x'], rows['w']] = -identity
    P[rows['xn'], rows['w']] = discount * identity

    # Only context features are read by V, so V @ q vanishes.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    if spec['algorithm'] == 'actor-critic':
        V[rows['lam'], rows['g']] = scale * spec['alpha'] * np.eye(spec['m'])
        critic_rate = spec['beta']
    else:
        critic_rate = spec['alpha']
    V[rows['w'], rows['x']] = scale * critic_rate * identity

    with open(out_path, 'wb') as file:
        np.savez(file, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
