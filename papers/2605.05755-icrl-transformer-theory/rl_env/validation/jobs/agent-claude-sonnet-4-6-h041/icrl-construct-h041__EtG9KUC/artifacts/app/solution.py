import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    beta = spec['beta']
    gamma = spec['gamma']
    algo = spec['algorithm']
    nf = spec['next_features']  # 'raw' or 'discounted'
    norm = spec['normalization']  # 'sum' or 'mean'

    # Parse block positions
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    lam_s, lam_e = blocks['lam']
    w_s, w_e = blocks['w']
    g_s, g_e = blocks['g']
    xn_s, xn_e = blocks['xn']
    one_s, one_e = blocks['one']
    x_s, x_e = blocks['x']
    r_s, r_e = blocks['r']

    d = w_e - w_s   # critic feature dim
    m = g_e - g_s   # actor feature dim (= lam dim)

    # The layer: out = H + (1/n) * V @ H @ (H.T @ P @ H)
    # For query column q=n:
    #   update[q] = (1/n) * V @ sum_j [ (H[:,j].T @ P @ H[:,q]) * H[:,j] ]
    #
    # We want (H[:,j].T @ P @ H[:,q]) = delta_j
    #   delta_j = r_j + gamma * w . xn_j - w . x_j
    #
    # H[:,q] has: lam at lam_s:lam_e, w at w_s:w_e, one=1 at one_s
    # H[:,j] has: g_j at g_s:g_e, xn_j at xn_s:xn_e, x_j at x_s:x_e, r_j at r_s:r_e
    #
    # So H[:,j].T @ P @ H[:,q]
    #   = sum over rows i of H[i,j] * (P @ H[:,q])[i]
    #   = g_j . (P @ H[:,q])[g_s:g_e]
    #     + xn_j . (P @ H[:,q])[xn_s:xn_e]
    #     + x_j . (P @ H[:,q])[x_s:x_e]
    #     + r_j * (P @ H[:,q])[r_s]
    #
    # (P @ H[:,q])[i] = sum_k P[i,k] * H[k,q]
    #   H[k,q] is nonzero for k in lam block (lam), w block (w), one block (1)
    #
    # For delta_j = r_j*1 + gamma*(w . xn_j) - (w . x_j):
    #   We need:
    #     For r term: r_j * (P @ H_q)[r_s] = r_j * 1
    #       => sum_k P[r_s, k] * H[k,q] = 1
    #       => P[r_s, one_s] * 1 = 1  => P[r_s, one_s] = 1
    #     For gamma*w.xn_j term: gamma*(xn_j . (P@H_q)[xn_s:xn_e]) 
    #       Wait - we need xn_j . (P@H_q)[xn_s:xn_e] = gamma * w . xn_j
    #       => (P@H_q)[xn_s+k] = gamma * w[k] for k=0..d-1
    #       => sum_l P[xn_s+k, l] * H[l,q] = gamma * w[k]
    #       => P[xn_s+k, w_s+k2] * w[k2]  ... need P[xn_s:xn_e, w_s:w_e] = gamma * I
    #     For -w.x_j term: x_j . (P@H_q)[x_s:x_e] = -w.x_j
    #       => (P@H_q)[x_s:x_e] = -w
    #       => P[x_s:x_e, w_s:w_e] = -I
    #     g_j terms: g_j . (P@H_q)[g_s:g_e] = 0
    #       => (P@H_q)[g_s:g_e] = 0 (fine if P[g_s:g_e, :] rows don't pick up query)
    #
    # So set:
    #   P[r_s, one_s] = 1
    #   P[xn_s:xn_e, w_s:w_e] = gamma * I_d
    #   P[x_s:x_e, w_s:w_e] = -I_d
    # Everything else in P = 0.
    #
    # Now we need V such that:
    #   (1/n) * V @ (sum_j delta_j * H[:,j]) = desired update on query
    #
    # sum_j delta_j * H[:,j] has:
    #   g block: sum_j delta_j * g_j
    #   xn block: sum_j delta_j * xn_j
    #   x block: sum_j delta_j * x_j
    #   r block: sum_j delta_j * r_j
    #
    # Desired:
    #   lam block update: alpha * sum_j delta_j * g_j   (normalization='sum')
    #   w block update:   beta  * sum_j delta_j * x_j
    #
    # (1/n) factor: so V must map:
    #   g block -> lam block with factor n*alpha
    #   x block -> w block with factor n*beta
    #
    # norm='mean' would divide by n already, so factor would be alpha/beta only
    # norm='sum' means no division, so factor is n*alpha, n*beta

    if norm == 'sum':
        v_lam_g = n * alpha  # V[lam, g] = n*alpha * I_m
        v_w_x   = n * beta   # V[w, x] = n*beta * I_d
    else:  # 'mean'
        v_lam_g = alpha
        v_w_x   = beta

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # Build P
    P[r_s, one_s] = 1.0
    # xn block rows, w block cols: gamma * I
    for k in range(d):
        if nf == 'raw':
            P[xn_s + k, w_s + k] = gamma
        else:  # 'discounted': xn already holds gamma*x_{j+1}
            P[xn_s + k, w_s + k] = 1.0
    # x block rows, w block cols: -I
    for k in range(d):
        P[x_s + k, w_s + k] = -1.0

    # Build V
    # lam rows from g cols
    if algo == 'actor-critic':
        for k in range(m):
            V[lam_s + k, g_s + k] = v_lam_g
    # w rows from x cols
    for k in range(d):
        V[w_s + k, x_s + k] = v_w_x

    np.savez(out_path, P=P, V=V)
    print('Saved P and V to', out_path)

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
