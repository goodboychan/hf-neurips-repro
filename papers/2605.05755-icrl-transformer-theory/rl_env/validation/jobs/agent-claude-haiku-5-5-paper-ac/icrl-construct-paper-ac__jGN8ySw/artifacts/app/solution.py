import sys
import numpy as np

def main():
    out_path = sys.argv[2]
    D = 101
    d = 9
    m = 36
    alpha = 0.2
    beta = 0.8
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    # h_j^T P h_q = r_j + w.(xn_j - x_j) = delta_j
    P[18, 55] = 1.0
    for k in range(d):
        P[9 + k, 92 + k] = 1.0
        P[k, 92 + k] = -1.0
    # lambda rows: alpha * g_j * delta_j
    for i in range(m):
        V[56 + i, 19 + i] = alpha
    # w rows: beta * x_j * delta_j
    for k in range(d):
        V[92 + k, k] = beta
    np.savez(out_path, P=P, V=V)

if __name__ == '__main__':
    main()
