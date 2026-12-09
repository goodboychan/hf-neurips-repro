import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out_path = sys.argv[2]
    D = int(spec['D'])
    d = int(spec['d'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    blocks = {b['name']: b['start'] for b in spec['blocks']}
    w0 = blocks['w']
    x0 = blocks['x']
    xn0 = blocks['xn']
    r0 = blocks['r']
    o0 = blocks['one']
    g = gamma if spec['next_features'] == 'raw' else 1.0
    if spec['normalization'] == 'mean':
        scale = alpha
    else:
        scale = alpha * n
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    for i in range(d):
        P[xn0 + i, w0 + i] = g
        P[x0 + i, w0 + i] = -1.0
        V[w0 + i, x0 + i] = scale
    P[r0, o0] = 1.0
    np.savez(out_path, P=P, V=V)

if __name__ == '__main__':
    main()
