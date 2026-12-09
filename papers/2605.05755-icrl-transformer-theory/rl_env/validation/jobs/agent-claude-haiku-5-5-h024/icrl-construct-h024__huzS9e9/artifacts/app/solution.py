import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = int(spec.get('D', 113))
    d = int(spec.get('d', 36))
    n = int(spec.get('n', 40))
    alpha = float(spec.get('alpha', 0.4))
    xn_start, x_start, w_start, r_start, one_start = 41, 77, 2, 0, 1
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    scale = alpha * n
    P[r_start, one_start] = scale
    for i in range(d):
        P[xn_start + i, w_start + i] = scale
        P[x_start + i, w_start + i] = -scale
        V[w_start + i, x_start + i] = 1.0
    np.savez(out, P=P, V=V)

main()
