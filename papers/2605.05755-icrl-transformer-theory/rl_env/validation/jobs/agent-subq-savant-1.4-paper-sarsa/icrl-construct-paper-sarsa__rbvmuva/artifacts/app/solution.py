import sys, json
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)
    D = int(spec['D'])
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    blocks = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}
    xs, xe = blocks['x']
    ns, ne = blocks['xn']
    rs, re = blocks['r']
    os, oe = blocks['one']
    ws, we = blocks['w']
    d = we - ws
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    P[rs:re, os:oe] = 1.0
    next_scale = gamma if spec.get('next_features', 'discounted') == 'raw' else 1.0
    P[ns:ne, ws:we] = next_scale * np.eye(d)
    P[xs:xe, ws:we] = -np.eye(d)
    norm_scale = float(spec.get('n', 20)) if spec.get('normalization', 'mean') == 'sum' else 1.0
    V[ws:we, xs:xe] = alpha * norm_scale * np.eye(d)
    np.savez(out_path, P=P, V=V)


if __name__ == '__main__':
    main()
