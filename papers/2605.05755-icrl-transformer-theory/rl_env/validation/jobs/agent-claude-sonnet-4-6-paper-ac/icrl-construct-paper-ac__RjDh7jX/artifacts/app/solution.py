import sys
import json
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    alpha = spec['alpha']
    beta = spec['beta']

    # Parse block row ranges
    rows = {}
    for block in spec['blocks']:
        rows[block['name']] = (block['start'], block['stop'])

    x_start, x_stop = rows['x']       # 0-8, size d=9
    xn_start, xn_stop = rows['xn']    # 9-17, size d=9
    r_start, r_stop = rows['r']       # 18-18, size 1
    g_start, g_stop = rows['g']       # 19-54, size m=36
    one_start, one_stop = rows['one'] # 55-55, size 1
    lam_start, lam_stop = rows['lam'] # 56-91, size m=36
    w_start, w_stop = rows['w']       # 92-100, size d=9

    d = x_stop - x_start
    m = g_stop - g_start

    # Build P (D x D)
    # P * q should give:
    #   rows x (0:d):   -w  (w is at rows w_start:w_stop of q)
    #   rows xn (d:2d): +w
    #   row r (2d):     1 * one (one is at row one_start of q)
    # 
    # P[x_start:x_stop, w_start:w_stop] = -I_d
    # P[xn_start:xn_stop, w_start:w_stop] = +I_d
    # P[r_start, one_start] = 1

    P = np.zeros((D, D), dtype=np.float64)
    P[x_start:x_stop, w_start:w_stop] = -np.eye(d)
    P[xn_start:xn_stop, w_start:w_stop] = np.eye(d)
    P[r_start, one_start] = 1.0

    # Build V (D x D)
    # V maps H[:,j] to increments:
    #   lam rows get alpha * g_j (g_j is at rows g_start:g_stop)
    #   w rows get beta * x_j (x_j is at rows x_start:x_stop)
    #
    # V[lam_start:lam_stop, g_start:g_stop] = alpha * I_m
    # V[w_start:w_stop, x_start:x_stop] = beta * I_d

    V = np.zeros((D, D), dtype=np.float64)
    V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(m)
    V[w_start:w_stop, x_start:x_stop] = beta * np.eye(d)

    np.savez(out_path, P=P, V=V)
    print(f"Saved P and V of shape ({D},{D}) to {out_path}")

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
