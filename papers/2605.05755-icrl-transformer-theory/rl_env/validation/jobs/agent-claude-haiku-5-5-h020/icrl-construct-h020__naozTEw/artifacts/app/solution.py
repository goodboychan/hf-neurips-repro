import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    beta = spec['beta']
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    # s_j = h_j^T P h_10 = r_j + (xn_j - x_j) . w
    P[93, 92] = 1.0
    for k in range(11):
        P[81 + k, 70 + k] = 1.0
        P[30 + k, 70 + k] = -1.0
    # lam rows 0..28 <- g rows 41..69 ; scale n*alpha
    for i in range(29):
        V[i, 41 + i] = n * alpha
    # w rows 70..80 <- x rows 30..40 ; scale n*beta
    for k in range(11):
        V[70 + k, 30 + k] = n * beta
    np.savez(out, P=P, V=V)

main()
