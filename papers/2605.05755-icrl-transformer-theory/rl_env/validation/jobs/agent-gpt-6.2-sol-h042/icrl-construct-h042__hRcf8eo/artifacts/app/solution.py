import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    blocks = {
        block['name']: slice(block['start'], block['stop'])
        for block in spec['blocks']
    }
    xn, w, r, one, x = (blocks[name] for name in ('xn', 'w', 'r', 'one', 'x'))
    identity = np.eye(spec['d'], dtype=np.float64)
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)

    next_scale = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    P[xn, w] = next_scale * identity
    P[x, w] = -identity
    P[r, one] = 1.0

    update_scale = spec['alpha']
    if spec['normalization'] == 'sum':
        update_scale *= spec['n']
    V[w, x] = update_scale * identity

    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
