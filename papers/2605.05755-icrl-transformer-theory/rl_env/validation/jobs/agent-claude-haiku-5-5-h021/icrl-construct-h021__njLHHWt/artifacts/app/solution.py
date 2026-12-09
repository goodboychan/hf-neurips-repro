import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = int(spec['D'])
    n = int(spec['n'])
    alpha = float(spec['alpha'])
    gamma = float(spec['gamma'])
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    xs, xe = blocks['x']
    rs, _ = blocks['r']
    ns, _ = blocks['xn']
    ws, we = blocks['w']
    d = xe - xs
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    # s_j = r_j + gamma * w.xn_j - w.x_j, read from the query column via P
    P[rs, ws + d] = 1.0
    for i in range(d):
        P[xs + i, ws + i] = -1.0
        P[ns + i, ws + i] = gamma
    # V maps x-block of context columns into w rows, scale n*alpha
    for i in range(d):
        V[ws + i, xs + i] = n * alpha
    np.savez(out, P=P, V=V)

if __name__ == '__main__':
    main()
