import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    b = {block['name']: slice(block['start'], block['stop'])
         for block in spec['blocks']}
    D = spec['D']
    eye = np.eye(spec['d'], dtype=np.float64)
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros_like(P)

    # For context h_j and query q, h_j.T @ P @ q is the SARSA residual.
    P[b['r'], b['one']] = 1.0
    P[b['xn'], b['w']] = (spec['gamma'] if spec['next_features'] == 'raw' else 1.0) * eye
    P[b['x'], b['w']] = -eye

    # V sends current features to the parameter block and annihilates q.
    scale = spec['alpha'] * (spec['n'] if spec['normalization'] == 'sum' else 1)
    V[b['w'], b['x']] = scale * eye

    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
