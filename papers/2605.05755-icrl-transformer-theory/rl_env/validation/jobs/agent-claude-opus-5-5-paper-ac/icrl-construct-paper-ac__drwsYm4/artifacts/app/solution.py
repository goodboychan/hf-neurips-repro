import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    D = spec['D']; n = spec['n']
    B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    def sl(name):
        a, b = B[name]; return slice(a, b)
    gamma = spec.get('gamma', 1.0)
    c = 1.0 if spec.get('next_features', 'discounted') == 'discounted' else gamma
    scale = 1.0 if spec.get('normalization', 'mean') == 'mean' else float(n)
    alpha = spec['alpha']
    P = np.zeros((D, D)); V = np.zeros((D, D))
    d = B['x'][1] - B['x'][0]
    I = np.eye(d)
    P[sl('r'), sl('one')] = 1.0
    P[sl('xn'), sl('w')] += c * I
    P[sl('x'), sl('w')] += -I
    if spec.get('algorithm') == 'actor-critic' and 'lam' in B and 'g' in B and spec.get('m', 0) > 0:
        m = B['g'][1] - B['g'][0]
        V[sl('lam'), sl('g')] = alpha * scale * np.eye(m)
        V[sl('w'), sl('x')] = spec['beta'] * scale * I
    else:
        V[sl('w'), sl('x')] = alpha * scale * I
    np.savez(sys.argv[2], P=P, V=V)

if __name__ == '__main__':
    main()
