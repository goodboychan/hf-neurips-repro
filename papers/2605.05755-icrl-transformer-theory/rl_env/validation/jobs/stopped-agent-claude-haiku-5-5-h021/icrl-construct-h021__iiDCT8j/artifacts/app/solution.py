import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    d = int(spec['d'])
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    xs = blocks['x'][0]
    r_row = blocks['r'][0]
    xn_s = blocks['xn'][0]
    w_s = blocks['w'][0]
    one_row = blocks['one'][0]
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    P[r_row, one_row] = 1.0
    for t in range(d):
        P[xn_s + t, w_s + t] = gamma
        P[xs + t, w_s + t] = -1.0
        V[w_s + t, xs + t] = n * alpha
    np.savez(out, P=P, V=V)

main()
