import json
import sys

import numpy as np


def main(spec_path, out_path):
    with open(spec_path, encoding='utf-8') as f:
        spec = json.load(f)

    blocks = {
        b['name']: slice(b['start'], b['stop']) for b in spec['blocks']
    }
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    I = np.eye(spec['d'], dtype=np.float64)
    next_scale = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    step_scale = spec['alpha'] * (spec['n'] if spec['normalization'] == 'sum' else 1)

    # The context-to-query score is the TD error.
    P[blocks['r'], blocks['one']] = 1.0
    P[blocks['x'], blocks['w']] = -I
    P[blocks['xn'], blocks['w']] = next_scale * I

    # Route each context feature vector to the parameter rows.
    V[blocks['w'], blocks['x']] = step_scale * I

    with open(out_path, 'wb') as f:
        np.savez(f, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
