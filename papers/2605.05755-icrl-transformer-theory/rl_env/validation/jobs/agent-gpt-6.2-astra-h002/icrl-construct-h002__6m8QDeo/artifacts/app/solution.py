import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path) as f:
        spec = json.load(f)
    b = {v['name']: slice(v['start'], v['stop']) for v in spec['blocks']}
    P = np.zeros((spec['D'], spec['D']), dtype=np.float64)
    V = np.zeros_like(P)

    # Context-to-query score: reward plus the change in critic value.
    eye_d = np.eye(spec['d'])
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[b['r'], b['one']] = 1.0
    P[b['x'], b['w']] = -eye_d
    P[b['xn'], b['w']] = discount * eye_d

    # Context values: the two update directions share the same TD score.
    scale = 1.0 if spec['normalization'] == 'mean' else spec['n']
    V[b['lam'], b['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[b['w'], b['x']] = scale * spec['beta'] * eye_d

    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
