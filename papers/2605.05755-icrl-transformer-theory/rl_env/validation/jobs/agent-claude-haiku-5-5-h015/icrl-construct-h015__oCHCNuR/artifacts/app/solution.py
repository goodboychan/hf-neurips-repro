import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = spec["D"]
    alpha = spec["alpha"]
    n = spec["n"]
    d = spec["d"]
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    # scalar per context column j: r_j + w.xn_j - w.x_j (query constant row 0 = 1)
    P[22, 0] = 1.0
    for k in range(d):
        P[7 + k, 13 + k] = 1.0
        P[1 + k, 13 + k] = -1.0
        # route x_j into w rows; 1/n normalization cancels the n
        V[13 + k, 1 + k] = alpha * n
    np.savez(out, P=P, V=V)

main()
