import sys
import numpy as np

def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    D = 87
    gamma = 0.9
    n = 40
    alpha = 0.5
    beta = 0.3
    P = np.zeros((D, D))
    V = np.zeros((D, D))
    # delta_j = r_j + gamma*(w.xn_j) - w.x_j, read as H_j^T P H_query
    P[86, 70] = 1.0
    for i in range(15):
        P[55 + i, 20 + i] = gamma
        P[71 + i, 20 + i] = -1.0
    # lam' = lam + alpha*sum delta_j g_j ; (1/n)*c = alpha
    V[0:20, 35:55] = np.eye(20) * (alpha * n)
    # w' = w + beta*sum delta_j x_j ; (1/n)*c = beta
    V[20:35, 71:86] = np.eye(15) * (beta * n)
    np.savez(out_path, P=P, V=V)

if __name__ == '__main__':
    main()
