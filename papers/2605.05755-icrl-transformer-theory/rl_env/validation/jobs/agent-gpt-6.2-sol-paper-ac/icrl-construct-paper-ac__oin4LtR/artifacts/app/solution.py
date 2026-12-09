import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as source:
        spec = json.load(source)

    block = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    critic_eye = np.eye(spec['d'], dtype=np.float64)

    # Each context-to-query score is the TD error. The self-score is zero.
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[block['x'], block['w']] = -critic_eye
    P[block['xn'], block['w']] = discount * critic_eye
    P[block['r'], block['one']] = 1.0

    # Route the score-weighted context features to the parameter blocks.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1
    V[block['lam'], block['g']] = scale * spec['alpha'] * np.eye(spec['m'], dtype=np.float64)
    V[block['w'], block['x']] = scale * spec['beta'] * critic_eye

    with open(output_path, 'wb') as output:
        np.savez(output, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
