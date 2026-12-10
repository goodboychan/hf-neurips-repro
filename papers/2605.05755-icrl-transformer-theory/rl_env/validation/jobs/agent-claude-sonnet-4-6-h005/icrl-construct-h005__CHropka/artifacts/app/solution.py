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
    # next_features is 'raw' so we multiply by gamma
    # normalization is 'mean' so we divide by n (already done by layer's 1/n factor)

    # Block indices
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    
    one_s, one_e = blocks['one']    # 0:1
    lam_s, lam_e = blocks['lam']    # 1:16
    w_s, w_e = blocks['w']          # 16:21
    xn_s, xn_e = blocks['xn']       # 21:26
    x_s, x_e = blocks['x']          # 26:31
    aux_s, aux_e = blocks['aux']     # 31:33
    g_s, g_e = blocks['g']          # 33:48
    r_s, r_e = blocks['r']          # 48:49

    d = spec['d']   # 5, size of x, xn, w
    m = spec['m']   # 15, size of g, lam

    # The layer computes for query column (col n=5):
    # update = (1/n) * V @ sum_{j=0}^{n-1} h_j * (h_j^T @ P @ h_5)
    #
    # h_j (context col j) has nonzero blocks: xn[j], x[j], aux[j], g[j], r[j]
    # h_5 (query col) has nonzero blocks: one=1, lam, w
    #
    # We want h_j^T @ P @ h_5 = delta_j = r_j + gamma*(w . xn_j) - w . x_j
    #
    # h_5 = [0]*one_s + [1] + lam_vec + w_vec + [0]*rest
    # (one=1, lam=lambda, w=w, everything else 0)
    #
    # So P @ h_5 must produce a vector p5 such that:
    # h_j . p5 = r_j + gamma*(w . xn_j) - w . x_j
    #
    # h_j has: xn block = xn_j, x block = x_j, g block = g_j, r block = r_j
    # So we need:
    #   p5[r_s:r_e] = 1  (to pick up r_j)
    #   p5[xn_s:xn_e] = gamma * w  (to pick up gamma*w.xn_j)
    #   p5[x_s:x_e] = -w  (to pick up -w.x_j)
    #
    # P @ h_5 must equal this p5.
    # h_5 nonzero parts: one (row 0) = 1, lam (rows 1:16), w (rows 16:21)
    #
    # So P @ h_5 = P[:,0]*1 + P[:,1:16]*lam + P[:,16:21]*w
    # We need:
    #   result[r_s] = 1  -> P[r_s, 0] = 1 (from 'one' block)
    #   result[xn_s:xn_e] = gamma*w -> P[xn_s:xn_e, w_s:w_e] * w = gamma*w
    #     -> P[xn_s:xn_e, w_s:w_e] = gamma * I_d
    #   result[x_s:x_e] = -w -> P[x_s:x_e, w_s:w_e] = -I_d
    #
    # Build P
    P = np.zeros((D, D), dtype=np.float64)
    
    # r_j contribution: P[r_s, one_s] = 1
    P[r_s, one_s] = 1.0
    
    # gamma * w . xn_j: P[xn_s:xn_e, w_s:w_e] = gamma * I_d
    P[xn_s:xn_e, w_s:w_e] = gamma * np.eye(d)
    
    # -w . x_j: P[x_s:x_e, w_s:w_e] = -I_d
    P[x_s:x_e, w_s:w_e] = -np.eye(d)

    # Now: h_j^T @ P @ h_5 = delta_j  ✓
    #
    # Next, V @ h_j must contribute to:
    #   lam rows: alpha * delta_j * g_j  (since (1/n)*V*sum_j h_j*delta_j -> lam update = alpha*(1/n)*sum delta_j*g_j)
    #   w rows:   beta * delta_j * x_j
    # 
    # h_j has g block at rows g_s:g_e and x block at rows x_s:x_e
    # So:
    #   V[lam_s:lam_e, g_s:g_e] = alpha * I_m  (picks up g_j, scales by alpha)
    #   V[w_s:w_e, x_s:x_e] = beta * I_d       (picks up x_j, scales by beta)
    #
    # Build V
    V = np.zeros((D, D), dtype=np.float64)
    
    # lam update: alpha * g_j
    V[lam_s:lam_e, g_s:g_e] = alpha * np.eye(m)
    
    # w update: beta * x_j
    V[w_s:w_e, x_s:x_e] = beta * np.eye(d)

    # Final check: layer update to query col =
    # (1/n) * V * sum_j h_j * delta_j
    # For lam: (1/n) * alpha * sum_j delta_j * g_j = alpha * (1/n) * sum_j delta_j * g_j ✓
    # For w:   (1/n) * beta * sum_j delta_j * x_j  = beta * (1/n) * sum_j delta_j * x_j  ✓
    # (The 1/n from the layer equals the 1/n normalization, so 'mean' is handled correctly)
    
    np.savez(out_path, P=P, V=V)
    print(f'Saved P and V of shape ({D},{D}) to {out_path}')

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
