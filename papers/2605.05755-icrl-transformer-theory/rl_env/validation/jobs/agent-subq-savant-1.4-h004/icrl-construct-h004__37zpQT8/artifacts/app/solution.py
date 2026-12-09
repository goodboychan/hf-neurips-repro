import json, sys
import numpy as np


def main():
    with open(sys.argv[1]) as f:
        spec = json.load(f)
    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    rows = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    rs, re = rows['r']
    xs, xe = rows['x']
    xns, xne = rows['xn']
    os_, oe = rows['one']
    ws, we = rows['w']
    d = xe - xs
    g = gamma if spec['next_features'] == 'raw' else 1.0
    P[rs, os_] = 1.0
    P[xns:xne, ws:we] = g * np.eye(d)
    P[xs:xe, ws:we] = -np.eye(d)
    scale = alpha * (n if spec['normalization'] == 'sum' else 1.0)
    V[ws:we, xs:xe] = scale * np.eye(d)
    np.savez(sys.argv[2], P=P, V=V)


if __name__ == '__main__':
    main()
