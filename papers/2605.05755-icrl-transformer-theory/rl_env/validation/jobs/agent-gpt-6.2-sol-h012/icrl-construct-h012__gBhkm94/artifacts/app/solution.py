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

    w, x, xn = (blocks[name] for name in ('w', 'x', 'xn'))
    critic_identity = np.eye(spec['d'])
    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[blocks['r'], blocks['one']] = 1.0
    P[x, w] = -critic_identity
    P[xn, w] = discount * critic_identity

    # Cancel the layer's averaging only when the target uses a sum.
    scale = spec['n'] if spec['normalization'] == 'sum' else 1.0
    V[blocks['lam'], blocks['g']] = scale * spec['alpha'] * np.eye(spec['m'])
    V[w, x] = scale * spec['beta'] * critic_identity

    with open(output_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
