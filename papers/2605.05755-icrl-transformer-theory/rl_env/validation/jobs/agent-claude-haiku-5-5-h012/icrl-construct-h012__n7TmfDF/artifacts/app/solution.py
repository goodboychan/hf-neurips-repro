import sys, json
import numpy as np

def main():
    spec = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    beta = spec['beta']
    gamma = spec['gamma']
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    wS, wE = blocks['w']
    wlen = wE - wS
    xS, xE = blocks['x']
    xnS, xnE = blocks['xn']
    rS = blocks['r'][0]
    gS, gE = blocks['g']
    lamS, lamE = blocks['lam']
    one = blocks['one'][0]
    disc = spec['next_features'] == 'discounted'
    d = n if spec['normalization'] == 'mean' else 1.0
    coef_a = alpha * n / d
    coef_b = beta * n / d
    P = np.zeros((D, D))
    V = np.zeros((D, D))
    # score s_j = r_j + w.xn_j - w.x_j
    P[rS, one] = 1.0
    for k in range(wlen):
        P[xnS + k, wS + k] = 1.0 if disc else gamma
        P[xS + k, wS + k] = -1.0
    # value: lam rows <- g_j, w rows <- x_j
    for m in range(lamE - lamS):
        V[lamS + m, gS + m] = coef_a
    for k in range(wlen):
        V[wS + k, xS + k] = coef_b
    np.savez(out, P=P, V=V)

main()
