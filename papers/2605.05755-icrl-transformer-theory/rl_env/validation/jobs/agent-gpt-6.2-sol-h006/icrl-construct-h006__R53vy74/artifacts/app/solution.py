import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path, encoding='utf-8') as spec_file:
        spec = json.load(spec_file)
    block = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)

    critic_identity = np.eye(spec['d'], dtype=np.float64)
    next_scale = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[block['r'], block['one']] = 1.0
    P[block['x'], block['w']] = -critic_identity
    P[block['xn'], block['w']] = next_scale * critic_identity

    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[block['lam'], block['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[block['w'], block['x']] = scale * spec['beta'] * critic_identity

    with open(out_path, 'wb') as out_file:
        np.savez(out_file, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
