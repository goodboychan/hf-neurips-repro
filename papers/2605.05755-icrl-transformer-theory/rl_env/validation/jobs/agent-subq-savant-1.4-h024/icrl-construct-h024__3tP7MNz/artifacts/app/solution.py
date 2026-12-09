import json
import sys

import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, 'r') as f:
        spec = json.load(f)

    D = int(spec['D'])
    d = int(spec['d'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    blocks = {b['name']: b for b in spec['blocks']}

    r = blocks['r']['start']
    one = blocks['one']['start']
    w = blocks['w']['start']
    xn = blocks['xn']['start']
    x = blocks['x']['start']

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    P[r, one] = 1.0
    for a in range(d):
        P[xn + a, w + a] = 1.0
        P[x + a, w + a] = -1.0
        V[w + a, x + a] = alpha * n

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
