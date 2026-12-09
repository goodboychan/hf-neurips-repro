import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path) as f:
        s = json.load(f)
    b = {v['name']: slice(v['start'], v['stop']) for v in s['blocks']}
    P = np.zeros((s['D'], s['D']), dtype=np.float64)
    V = np.zeros_like(P)

    eye = np.eye(s['d'])
    discount = s['gamma'] if s['next_features'] == 'raw' else 1.0
    P[b['xn'], b['w']] = discount * eye
    P[b['x'], b['w']] = -eye
    P[b['r'], b['one']] = 1.0

    scale = s['n'] if s['normalization'] == 'sum' else 1.0
    V[b['lam'], b['g']] = scale * s['alpha'] * np.eye(s['m'])
    V[b['w'], b['x']] = scale * s['beta'] * eye
    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
