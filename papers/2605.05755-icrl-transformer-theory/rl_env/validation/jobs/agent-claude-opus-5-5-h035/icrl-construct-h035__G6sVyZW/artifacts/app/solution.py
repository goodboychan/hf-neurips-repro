import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    D = spec['D']; n = spec['n']
    alpha = spec['alpha']; gamma = spec['gamma']
    b = {blk['name']: (blk['start'], blk['stop']) for blk in spec['blocks']}
    def s(name):
        a, c = b[name]; return slice(a, c)
    d = b['w'][1] - b['w'][0]
    g = gamma if spec.get('next_features', 'raw') == 'raw' else 1.0
    P = np.zeros((D, D)); V = np.zeros((D, D))
    I = np.eye(d)
    P[s('r'), s('one')] = 1.0
    P[s('xn'), s('w')] = g * I
    P[s('x'), s('w')] = -I
    scale = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
    V[s('w'), s('x')] = alpha * scale * I
    np.savez(sys.argv[2], P=P, V=V)

if __name__ == '__main__':
    main()
