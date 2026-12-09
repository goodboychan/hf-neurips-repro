import json
import sys

import numpy as np


def main(spec_path, output_path):
    with open(spec_path, encoding='utf-8') as src:
        spec = json.load(src)

    blocks = {b['name']: slice(b['start'], b['stop']) for b in spec['blocks']}
    shape = (spec['D'], spec['D'])
    P = np.zeros(shape, dtype=np.float64)
    V = np.zeros(shape, dtype=np.float64)
    eye = np.eye(spec['d'], dtype=np.float64)

    discount = spec['gamma'] if spec['next_features'] == 'raw' else 1.0
    step = spec['alpha'] * (spec['n'] if spec['normalization'] == 'sum' else 1)

    P[blocks['r'], blocks['one']] = 1.0
    P[blocks['xn'], blocks['w']] = discount * eye
    P[blocks['x'], blocks['w']] = -eye
    V[blocks['w'], blocks['x']] = step * eye

    with open(output_path, 'wb') as out:
        np.savez(out, P=P, V=V)


if __name__ == '__main__':
    main(*sys.argv[1:])
