import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    D = spec['D']; n = spec['n']
    alpha = spec['alpha']; gamma = spec['gamma']
    b = {blk['name']: (blk['start'], blk['stop']) for blk in spec['blocks']}
    P = np.zeros((D, D)); V = np.zeros((D, D))
    g = gamma if spec.get('next_features', 'raw') == 'raw' else 1.0
    scale = alpha * n if spec.get('normalization', 'sum') == 'sum' else alpha
    ws, we = b['w']; xs, _ = b['x']; ns, _ = b['xn']
    d = we - ws
    P[b['r'][0], b['one'][0]] = 1.0
    for i in range(d):
        P[ns + i, ws + i] = g
        P[xs + i, ws + i] = -1.0
        V[ws + i, xs + i] = scale
    np.savez(sys.argv[2], P=P, V=V)

if __name__ == '__main__':
    main()
