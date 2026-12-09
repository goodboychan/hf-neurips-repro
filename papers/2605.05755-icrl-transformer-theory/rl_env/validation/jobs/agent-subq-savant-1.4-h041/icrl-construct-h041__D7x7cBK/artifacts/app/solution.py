import json
import sys
import numpy as np


def main():
    spec_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(spec_path, 'r') as f:
        spec = json.load(f)

    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    beta = float(spec['beta'])
    gamma = float(spec['gamma'])

    blocks = {}
    for b in spec['blocks']:
        blocks[b['name']] = (int(b['start']), int(b['stop']))

    def sl(name):
        s, e = blocks[name]
        return slice(s, e)

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    lam = sl('lam')
    w = sl('w')
    g = sl('g')
    xn = sl('xn')
    one = sl('one')
    x = sl('x')
    r = sl('r')

    next_factor = 1.0 if spec['next_features'] == 'discounted' else gamma
    scale = 1.0 if spec['normalization'] == 'mean' else float(n)

    P[xn, w] = next_factor * np.eye(blocks['xn'][1] - blocks['xn'][0],
                                   blocks['w'][1] - blocks['w'][0])
    P[x, w] = -np.eye(blocks['x'][1] - blocks['x'][0],
                     blocks['w'][1] - blocks['w'][0])
    P[r, one] = 1.0

    V[lam, g] = scale * alpha * np.eye(blocks['lam'][1] - blocks['lam'][0],
                                     blocks['g'][1] - blocks['g'][0])
    V[w, x] = scale * beta * np.eye(blocks['w'][1] - blocks['w'][0],
                                  blocks['x'][1] - blocks['x'][0])

    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
