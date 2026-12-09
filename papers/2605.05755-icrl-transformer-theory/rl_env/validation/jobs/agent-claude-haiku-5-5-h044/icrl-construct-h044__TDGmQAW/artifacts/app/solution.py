import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    beta = float(spec['beta'])
    gamma = float(spec['gamma'])
    norm = float(n) if spec['normalization'] == 'mean' else 1.0
    disc = spec['next_features'] == 'discounted'
    d = int(spec['d'])
    m = int(spec['m'])
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    # delta_j = r_j + gamma*(w.xn_j) - w.x_j, via h_j^T P q
    P[16, 52] = 1.0
    for i in range(d):
        P[8 + i, i] = -1.0
        P[44 + i, 8 + i] = 1.0 if disc else gamma
    # lam' = lam + alpha * sum_j delta_j g_j
    for k in range(m):
        V[53 + k, 17 + k] = n * alpha / norm
    # w' = w + beta * sum_j delta_j x_j
    for i in range(d):
        V[8 + i, i] = n * beta / norm
    np.savez(out, P=P, V=V)

if __name__ == '__main__':
    main()
