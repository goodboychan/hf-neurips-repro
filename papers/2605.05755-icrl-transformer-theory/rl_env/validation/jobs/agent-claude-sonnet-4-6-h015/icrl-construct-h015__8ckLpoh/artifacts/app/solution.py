import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    one_s, one_e = blocks['one']
    x_s, x_e = blocks['x']
    xn_s, xn_e = blocks['xn']
    w_s, w_e = blocks['w']
    r_s, r_e = blocks['r']

    d = x_e - x_s

    P = np.zeros((D, D), dtype=np.float64)
    P[xn_s:xn_e, w_s:w_e] = np.eye(d)
    P[x_s:x_e, w_s:w_e] = -np.eye(d)
    P[r_s:r_e, one_s:one_e] = np.ones((r_e - r_s, one_e - one_s))

    V = np.zeros((D, D), dtype=np.float64)
    V[w_s:w_e, x_s:x_e] = alpha * n * np.eye(d)

    np.savez(out_path, P=P, V=V)
    print('Saved P and V of shape', (D, D))

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
