import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    gamma = spec['gamma']
    next_features = spec['next_features']  # 'raw'
    normalization = spec['normalization']  # 'mean'

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    ws, we = blocks['w']    # 0, 16
    xs, xe = blocks['x']    # 16, 32
    xns, xne = blocks['xn'] # 32, 48
    rs, re = blocks['r']    # 48, 49
    ones, one_e = blocks['one'] # 49, 50

    d = we - ws  # 16

    # normalization factor: 'mean' means the layer already divides by n
    # so the (1/n) in the layer formula matches the (1/n) in the update
    norm_factor = 1.0 if normalization == 'mean' else n
    # gamma factor for xn
    gam = gamma if next_features == 'raw' else 1.0

    # The layer computes:
    # out_col_n = h_n + (1/n) * V @ H @ (H^T @ P @ h_n)
    # where h_n is the query column (col n of H)
    #
    # We want the w-block of out_col_n to equal:
    # w + alpha*(1/n)*sum_j delta_j * x_j
    # where delta_j = r_j + gamma*(w . xn_j) - (w . x_j)
    #
    # Expanding:
    # w + alpha*(1/n) * sum_j [r_j + gamma*(w.xn_j) - (w.x_j)] * x_j
    # = w + alpha*(1/n) * [sum_j r_j*x_j + gamma*sum_j (w.xn_j)*x_j - sum_j (w.x_j)*x_j]
    #
    # The term (1/n)*V @ H @ (H^T @ P @ h_n):
    # Let c = H^T @ P @ h_n  (shape: (n+1,))
    # Then result = (1/n) * V @ H @ c = (1/n) * V @ (sum_k c_k * h_k)
    # where h_k is column k of H.
    #
    # We want this to equal:
    # alpha * (1/n) * sum_j [r_j + gamma*(w.xn_j) - (w.x_j)] * x_j
    # at the w-block rows.
    #
    # Let's think of P as operating on the query column h_n.
    # h_n has: w in rows ws:we, 1 in row ones.
    # So P @ h_n is a D-vector.
    #
    # Then H^T @ (P @ h_n) gives (n+1)-vector:
    # for context col j: h_j . (P @ h_n)
    # for query col n: h_n . (P @ h_n)
    #
    # We want to weight context column j by scalar:
    # s_j = r_j + gamma*(w.xn_j) - (w.x_j)
    # = [row rs of h_j] + gamma*[xn_j . w] - [x_j . w]
    # = h_j[rs] + gamma*(h_j[xns:xne] . h_n[ws:we]) - (h_j[xs:xe] . h_n[ws:we])
    #
    # This is a linear function of h_j and h_n.
    # Specifically s_j = h_j^T @ M @ h_n where M is D×D:
    # M[rs, ws:we] contributes r_j (from h_j[rs]=r_j, h_n[ws:we]=w)
    #   -> but we need coefficient 1 for r_j, so M must pick out h_j[rs] * (w . something)
    # Actually s_j = h_j[rs]*1 + gamma*h_j[xns:xne].w - h_j[xs:xe].w
    # We need this as h_j^T @ P_tilde @ h_n
    # where h_n has w at rows ws:we and 1 at row ones.
    #
    # s_j = h_j[rs] * 1 + gamma * sum_k h_j[xns+k]*h_n[ws+k] - sum_k h_j[xs+k]*h_n[ws+k]
    # = h_j[rs] * h_n[ones] * 1   (since h_n[ones]=1)
    # + gamma * sum_k h_j[xns+k]*h_n[ws+k]
    # - sum_k h_j[xs+k]*h_n[ws+k]
    #
    # So s_j = h_j^T @ P @ h_n where P has:
    # P[rs, ones] = 1  (picks up r_j * h_n[ones] = r_j * 1)
    # P[xns+k, ws+k] = gamma for k=0..d-1  (picks up gamma * xn_j[k] * w[k])
    # P[xs+k, ws+k] = -1 for k=0..d-1  (picks up -x_j[k] * w[k])
    #
    # Wait, h_j^T @ P @ h_n = sum_{a,b} h_j[a] * P[a,b] * h_n[b]
    # We want:
    # = h_j[rs] * h_n[ones]  -> P[rs, ones] = 1
    # + gamma * sum_k h_j[xns+k] * h_n[ws+k]  -> P[xns+k, ws+k] = gamma
    # - sum_k h_j[xs+k] * h_n[ws+k]  -> P[xs+k, ws+k] = -1
    #
    # This gives s_j = h_j^T @ P @ h_n (the scalar for context column j)
    # and c_j = s_j for j=0..n-1, and c_n = h_n^T @ P @ h_n (we don't want this)
    #
    # Now: (1/n) * V @ H @ c
    # = (1/n) * sum_j c_j * V @ h_j  (sum over all columns including query)
    # We want this at w-rows to equal:
    # alpha * (1/n) * sum_{j=0}^{n-1} s_j * x_j
    # = alpha * (1/n) * sum_j s_j * h_j[xs:xe]
    #
    # So we need V @ h_j at w-rows to give alpha * h_j[xs:xe]
    # i.e., V[ws:we, xs:xe] = alpha * I_d, all other columns of V in those rows = 0
    # (the query column contribution c_n * V @ h_n: at w-rows gives c_n * alpha * h_n[xs:xe]
    #  but h_n[xs:xe] = 0, so it's fine!)
    #
    # Also the query column of h_n at w-rows is w, so we need:
    # the correction at w-rows = alpha*(1/n)*sum_j s_j * x_j (from context cols)
    # + (1/n)*c_n * V@h_n at w-rows
    # c_n = h_n^T @ P @ h_n
    # h_n has w at ws:we, 0 at xs:xe, 0 at xns:xne, 0 at rs, 1 at ones
    # P @ h_n: row xs+k = P[xs+k, ws]*w[0]+...+P[xs+k,we-1]*w[d-1] = -w[k]
    #           row xns+k = gamma*w[k]
    #           row rs = P[rs,ones]*1 = 1 (but h_n[rs]=0)
    #           row ones = ?
    # h_n^T @ (P@h_n) = sum_a h_n[a]*(P@h_n)[a]
    # = w[k] * sum_k (P@h_n)[ws+k]  + 1*(P@h_n)[ones]
    # (P@h_n)[ws+k] = sum_b P[ws+k,b]*h_n[b] - P has no entries in row ws+k yet
    # (P@h_n)[ones] = sum_b P[ones,b]*h_n[b] - no entries in row ones yet
    # So c_n = 0, good! No contribution from query column.
    #
    # Summary:
    # P[rs, ones] = 1
    # P[xns+k, ws+k] = gamma, for k in range(d)
    # P[xs+k, ws+k] = -1, for k in range(d)
    # V[ws+k, xs+k] = alpha, for k in range(d)  (alpha * norm_factor if normalization='sum')
    # All other entries = 0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # P entries
    P[rs, ones] = 1.0
    for k in range(d):
        P[xns + k, ws + k] = gam
        P[xs + k, ws + k] = -1.0

    # V entries: V @ h_j at w-rows should give alpha * norm_factor * x_j
    # norm_factor=1 for 'mean', =n for 'sum'
    for k in range(d):
        V[ws + k, xs + k] = alpha * norm_factor

    np.savez(out_path, P=P, V=V)
    print(f"Saved P and V to {out_path}")

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
