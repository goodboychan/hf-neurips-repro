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

    # Parse block positions
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    lam_s, lam_e = blocks['lam']   # 0:29  (29 rows)
    x_s,   x_e   = blocks['x']     # 30:41 (11 rows)
    g_s,   g_e   = blocks['g']     # 41:70 (29 rows)
    w_s,   w_e   = blocks['w']     # 70:81 (11 rows)
    xn_s,  xn_e  = blocks['xn']    # 81:92 (11 rows)
    one_s, one_e = blocks['one']   # 92:93 (1 row)
    r_s,   r_e   = blocks['r']     # 93:94 (1 row)

    d = x_e - x_s   # critic feature dim = 11
    m = g_e - g_s   # actor score dim = 29

    # normalization factor
    # normalization='sum' means no division by n, but layer divides by n
    # so we need to multiply by n to cancel
    norm = n  # multiply weights by n to cancel the 1/n in the layer

    # -----------------------------------------------------------------------
    # Construct P (D x D)
    # We need: H[:,j]^T @ P @ h_q = delta_j
    # where delta_j = r_j + w . xn_j - w . x_j
    #
    # h_q has: w at rows w_s:w_e, 1 at row one_s
    # H[:,j] has: r_j at row r_s, xn_j at rows xn_s:xn_e, x_j at rows x_s:x_e
    #
    # H[:,j]^T @ P @ h_q
    #   = r_j * (e_r^T @ P @ h_q)  <-- need this = 1
    #   + xn_j^T @ P[xn_s:xn_e, :] @ h_q  <-- need this = w . xn_j => P[xn_s:xn_e, w_s:w_e] = I
    #   + x_j^T @ P[x_s:x_e, :] @ h_q    <-- need this = -w . x_j => P[x_s:x_e, w_s:w_e] = -I
    #
    # For r_j: row r_s of H[:,j] is r_j; h_q has 1 at one_s
    # So P[r_s, one_s] = 1
    # -----------------------------------------------------------------------
    P = np.zeros((D, D), dtype=np.float64)

    # r_j contribution: P[r_s, one_s] = 1
    P[r_s, one_s] = 1.0

    # xn_j contribution (discounted next features, coeff +1 with w)
    # H[xn_s:xn_e, j]^T @ P[xn_s:xn_e, w_s:w_e] @ w = xn_j . w
    # => P[xn_s:xn_e, w_s:w_e] = I
    xn_dim = xn_e - xn_s
    w_dim = w_e - w_s
    assert xn_dim == w_dim == d
    P[xn_s:xn_e, w_s:w_e] = np.eye(d)

    # x_j contribution: coeff -1 with w
    P[x_s:x_e, w_s:w_e] = -np.eye(d)

    # -----------------------------------------------------------------------
    # Construct V (D x D)
    # We need: (1/n) * V * sum_j delta_j * H[:,j]  to give:
    #   rows lam_s:lam_e: alpha * sum_j delta_j * g_j  (since normalization='sum')
    #   rows w_s:w_e:     beta  * sum_j delta_j * x_j
    #
    # sum_j delta_j * H[:,j] has:
    #   rows g_s:g_e:  sum_j delta_j * g_j
    #   rows x_s:x_e:  sum_j delta_j * x_j
    #   (other rows may have contributions too but we only care about lam and w output)
    #
    # (1/n) * V[lam_s:lam_e, g_s:g_e] * (sum_j delta_j * g_j) = alpha * sum_j delta_j * g_j
    # => V[lam_s:lam_e, g_s:g_e] = alpha * n * I
    #
    # (1/n) * V[w_s:w_e, x_s:x_e] * (sum_j delta_j * x_j) = beta * sum_j delta_j * x_j
    # => V[w_s:w_e, x_s:x_e] = beta * n * I
    # -----------------------------------------------------------------------
    V = np.zeros((D, D), dtype=np.float64)

    lam_dim = lam_e - lam_s
    g_dim = g_e - g_s
    assert lam_dim == g_dim == m
    V[lam_s:lam_e, g_s:g_e] = alpha * n * np.eye(m)
    V[w_s:w_e, x_s:x_e] = beta * n * np.eye(d)

    # Also need to handle the query column's self-contribution in H @ (H^T @ P @ H)
    # The query column h_q contributes: h_q * (h_q^T @ P @ h_q)
    # h_q^T @ P @ h_q = w^T @ P[w_s:w_e, ...] @ h_q + 1 * P[one_s, ...] @ h_q
    # P[w_s:w_e, ...] is all zeros, P[one_s, one_s] = 0 (we set P[r_s, one_s])
    # r_s != w_s and one_s, so h_q^T @ P @ h_q = 0 (h_q has zeros at r_s and
    # non-zero only at w_s:w_e and one_s=92)
    # P[one_s, one_s] = P[92, 92] = 0, P[w_s:w_e, w_s:w_e] = 0
    # So query self-contribution = 0. Good.

    np.savez(out_path, P=P, V=V)
    print(f'Saved P and V of shape ({D},{D}) to {out_path}')

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
