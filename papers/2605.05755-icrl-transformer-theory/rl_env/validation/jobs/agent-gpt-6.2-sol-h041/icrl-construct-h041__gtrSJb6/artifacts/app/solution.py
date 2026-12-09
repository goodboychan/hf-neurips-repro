import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    D = spec['D']
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros_like(P)
    critic_eye = np.eye(spec['d'])
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0

    P[blocks['xn'], blocks['w']] = discount * critic_eye
    P[blocks['x'], blocks['w']] = -critic_eye
    P[blocks['r'], blocks['one']] = 1.0

    V[blocks['lam'], blocks['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[blocks['w'], blocks['x']] = scale * spec['beta'] * critic_eye

    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
