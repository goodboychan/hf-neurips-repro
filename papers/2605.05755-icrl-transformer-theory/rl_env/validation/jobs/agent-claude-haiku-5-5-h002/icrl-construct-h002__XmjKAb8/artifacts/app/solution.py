import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = spec['D']
    d = spec['d']
    m = spec['m']
    gamma = spec['gamma']
    alpha = spec['alpha']
    beta = spec['beta']
    P = np.zeros((D, D))
    V = np.zeros((D, D))
    # blocks: lam 0:5, x 5:20, one 20:21, r 21:22, g 22:27, w 27:42, xn 42:57
    lam0, x0, one0, r0, g0, w0, xn0 = 0, 5, 20, 21, 22, 27, 42
    # delta_j = r_j + gamma * w.xn_j - w.x_j  (bilinear form h_j^T P q)
    P[r0, one0] = 1.0
    for i in range(d):
        P[xn0 + i, w0 + i] = gamma
        P[x0 + i, w0 + i] = -1.0
    # value: lam <- alpha * g_j, w <- beta * x_j
    for i in range(m):
        V[lam0 + i, g0 + i] = alpha
    for i in range(d):
        V[w0 + i, x0 + i] = beta
    np.savez(out, P=P, V=V)

main()
