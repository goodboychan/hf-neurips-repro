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
    next_features = spec['next_features']  # 'raw' or 'discounted'
    normalization = spec['normalization']  # 'sum' or 'mean'

    # Parse block positions
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    x_s, x_e = blocks['x']      # 0-7
    w_s, w_e = blocks['w']      # 8-15
    r_s, r_e = blocks['r']      # 16-16
    g_s, g_e = blocks['g']      # 17-43
    xn_s, xn_e = blocks['xn']   # 44-51
    one_s, one_e = blocks['one'] # 52-52
    lam_s, lam_e = blocks['lam'] # 53-79

    d = x_e - x_s   # feature dim = 8
    m = g_e - g_s   # actor dim = 27

    # The layer computes for query column (col n):
    # delta_out = (1/n) * V @ H @ q
    # where q[j] = H[:,j]^T @ P @ H[:,n]  for j=0..n-1
    # and q[n] = H[:,n]^T @ P @ H[:,n] (self-attention of query, we want this = 0)
    #
    # H[:,n] (query col) has:
    #   w at rows w_s:w_e
    #   1 at row one_s
    #   lam at rows lam_s:lam_e
    #   0 elsewhere
    #
    # H[:,j] (context col j) has:
    #   x_j at rows x_s:x_e
    #   r_j at row r_s
    #   g_j at rows g_s:g_e
    #   xn_j at rows xn_s:xn_e
    #   0 elsewhere
    #
    # We need q[j] = delta_j = r_j + gamma*(w . xn_j) - w . x_j
    #
    # q[j] = H[:,j]^T P H[:,n]
    # Contributions from H[:,n]:
    #   from w block (rows w_s:w_e): P[x_s:x_e, w_s:w_e] * w contributes to x part of H[:,j]
    #     => need x_j^T * P[x_s:x_e, w_s:w_e] * w = -w . x_j
    #        so P[x_s:x_e, w_s:w_e] = -I_d  (then x_j^T (-I) w = -x_j . w = -w . x_j) ✓
    #   from w block: P[xn_s:xn_e, w_s:w_e] * w contributes to xn part of H[:,j]
    #     => need xn_j^T * P[xn_s:xn_e, w_s:w_e] * w = gamma * w . xn_j
    #        (if next_features=='raw', gamma is applied; if 'discounted', xn already has gamma)
    #        so P[xn_s:xn_e, w_s:w_e] = gamma * I_d  (raw case)
    #   from one block (row one_s): P[r_s, one_s] * 1 contributes to r part of H[:,j]
    #     => need r_j * P[r_s, one_s] * 1 = r_j
    #        so P[r_s, one_s] = 1
    #
    # For V: we need V @ H[:,j] to have:
    #   at lam rows (lam_s:lam_e): n*alpha * g_j  (n to cancel the 1/n, since normalization='sum')
    #   at w rows (w_s:w_e): n*beta * x_j
    #
    # norm_factor: if normalization='sum', we need *n; if 'mean', factor=1
    norm_factor = n if normalization == 'sum' else 1.0

    # gamma_factor for xn
    gamma_factor = gamma if next_features == 'raw' else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # P construction:
    # P[x_rows, w_cols] = -I_d  (x_j^T * P[x,w] * w = x_j^T * (-I) * w = -x_j.w)
    for i in range(d):
        P[x_s + i, w_s + i] = -1.0

    # P[xn_rows, w_cols] = gamma_factor * I_d
    for i in range(d):
        P[xn_s + i, w_s + i] = gamma_factor

    # P[r_row, one_col] = 1
    P[r_s, one_s] = 1.0

    # V construction:
    # V[lam_rows, g_cols] = norm_factor * alpha * I_m
    for i in range(m):
        V[lam_s + i, g_s + i] = norm_factor * alpha

    # V[w_rows, x_cols] = norm_factor * beta * I_d
    for i in range(d):
        V[w_s + i, x_s + i] = norm_factor * beta

    np.savez(out_path, P=P, V=V)
    print(f"Saved P and V of shape ({D},{D}) to {out_path}")

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
