import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    D = spec['D']; n = spec['n']
    B = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    def sl(k):
        a, b = B[k]; return slice(a, b)
    gamma = spec['gamma']
    c = gamma if spec.get('next_features', 'discounted') == 'raw' else 1.0
    scale = float(n) if spec.get('normalization', 'mean') == 'sum' else 1.0
    P = np.zeros((D, D)); V = np.zeros((D, D))
    d = B['w'][1] - B['w'][0]
    I = np.eye(d)
    # h_j^T P h_q = r_j + c*xn_j.w - x_j.w
    P[sl('r'), sl('one')] = 1.0
    P[sl('xn'), sl('w')] = c * I
    P[sl('x'), sl('w')] = -I
    alpha = spec['alpha']
    if spec.get('algorithm') == 'actor-critic' and 'lam' in B and 'g' in B:
        m = B['lam'][1] - B['lam'][0]
        V[sl('lam'), sl('g')] = scale * alpha * np.eye(m)
        V[sl('w'), sl('x')] = scale * spec['beta'] * I
    else:
        V[sl('w'), sl('x')] = scale * alpha * I
    np.savez(sys.argv[2], P=P, V=V)

if __name__ == '__main__':
    main()
