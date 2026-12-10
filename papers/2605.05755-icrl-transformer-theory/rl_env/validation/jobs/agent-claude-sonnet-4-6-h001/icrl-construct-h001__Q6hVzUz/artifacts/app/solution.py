import numpy as np
import json
import sys

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)
    
    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    beta = spec['beta']
    gamma = spec['gamma']
    next_features = spec['next_features']  # 'discounted' means xn already has gamma
    normalization = spec['normalization']  # 'mean' means divide by n
    
    # Parse block indices
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    
    xn_s, xn_e = blocks['xn']   # 0, 16
    x_s, x_e   = blocks['x']    # 16, 32
    r_s, r_e   = blocks['r']    # 32, 33
    lam_s, lam_e = blocks['lam']  # 33, 67
    one_s, one_e = blocks['one']  # 67, 68
    w_s, w_e   = blocks['w']    # 68, 84
    g_s, g_e   = blocks['g']    # 84, 118
    
    d_xn = xn_e - xn_s  # 16
    d_x  = x_e - x_s    # 16
    d_r  = r_e - r_s    # 1
    d_lam = lam_e - lam_s  # 34
    d_w  = w_e - w_s    # 16
    d_g  = g_e - g_s    # 34
    
    # The layer: out = H + (1/n) * V * H * (H^T * P * H)
    # For query column q = H[:,n] (col 10):
    #   out[:,n] = q + (1/n) * V * sum_j H[:,j] * (H[:,j]^T * P * q)
    # 
    # We want:
    #   delta_j = r_j + w . xn_j - w . x_j   (xn already discounted)
    #   lam' = lam + alpha * (1/n) * sum_j delta_j * g_j
    #   w'   = w   + beta  * (1/n) * sum_j delta_j * x_j
    #
    # q has nonzero blocks:
    #   q[lam_s:lam_e] = lambda (current actor param)
    #   q[one_s:one_e] = 1
    #   q[w_s:w_e]     = w (current critic param)
    #
    # H[:,j] has nonzero blocks:
    #   H[xn_s:xn_e, j] = xn_j
    #   H[x_s:x_e, j]   = x_j
    #   H[r_s:r_e, j]   = r_j
    #   H[g_s:g_e, j]   = g_j
    #
    # We need H[:,j]^T * P * q = delta_j
    # = r_j + xn_j . w - x_j . w
    #
    # Let p = P * q. Then:
    # H[:,j]^T * p = r_j * p[r] + xn_j . p[xn] + x_j . p[x] + g_j . p[g]
    # = delta_j = r_j*1 + xn_j . w - x_j . w
    #
    # So we need:
    #   p[r_s:r_e] = 1    (scalar 1, so p[r_s] = 1)
    #   p[xn_s:xn_e] = w  (= q[w_s:w_e])
    #   p[x_s:x_e] = -w   (= -q[w_s:w_e])
    #   p[g_s:g_e] = 0
    #   p[lam_s:lam_e] = 0
    #   p[one_s] = 0
    #   p[w_s:w_e] = 0
    #
    # Since p = P*q and q has blocks lam, one=1, w:
    # p[r_s] = P[r_s, lam_s:lam_e].lam + P[r_s, one_s]*1 + P[r_s, w_s:w_e].w = 1
    #   => set P[r_s, one_s] = 1 (and others 0)
    # p[xn_s:xn_e] = P[xn_s:xn_e, w_s:w_e] * w = w
    #   => P[xn_s:xn_e, w_s:w_e] = I_{d_w} (identity, d_w=16)
    # p[x_s:x_e] = P[x_s:x_e, w_s:w_e] * w = -w
    #   => P[x_s:x_e, w_s:w_e] = -I_{d_w}
    #
    # Now for V:
    # out[:,n] = q + (1/n) * V * sum_j H[:,j] * delta_j
    # We want:
    #   lam' = lam + alpha * (1/n) * sum_j delta_j * g_j
    #   w'   = w   + beta  * (1/n) * sum_j delta_j * x_j
    #
    # (1/n) * V * sum_j H[:,j] * delta_j should produce vector with:
    #   rows lam_s:lam_e = alpha * (1/n) * sum_j delta_j * g_j
    #   rows w_s:w_e     = beta  * (1/n) * sum_j delta_j * x_j
    #   other rows = 0
    #
    # sum_j delta_j * H[:,j] is a vector with nonzero blocks:
    #   [xn_s:xn_e] = sum_j delta_j * xn_j
    #   [x_s:x_e]   = sum_j delta_j * x_j
    #   [r_s:r_e]   = sum_j delta_j * r_j
    #   [g_s:g_e]   = sum_j delta_j * g_j
    #
    # V * (sum_j delta_j * H[:,j]) should give:
    #   rows lam_s:lam_e = alpha * sum_j delta_j * g_j
    #   rows w_s:w_e     = beta  * sum_j delta_j * x_j
    #
    # So:
    #   V[lam_s:lam_e, g_s:g_e] = alpha * I_{d_g}  (d_g=34, d_lam=34)
    #   V[w_s:w_e, x_s:x_e]     = beta  * I_{d_x}  (d_x=16, d_w=16)
    
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # P construction
    # p[r] = 1 from q[one] = 1
    P[r_s, one_s] = 1.0
    # p[xn] = w from q[w]
    for i in range(d_xn):
        P[xn_s + i, w_s + i] = 1.0
    # p[x] = -w from q[w]
    for i in range(d_x):
        P[x_s + i, w_s + i] = -1.0
    
    # V construction
    # lam update: alpha * g
    for i in range(d_lam):
        V[lam_s + i, g_s + i] = alpha
    # w update: beta * x
    for i in range(d_w):
        V[w_s + i, x_s + i] = beta
    
    # Handle normalization: layer already divides by n (the (1/n) factor)
    # normalization='mean' means we divide by n, which the layer does automatically
    # So no extra scaling needed
    
    np.savez(out_path, P=P, V=V)
    print("Saved P and V to", out_path)
    print("P nonzero:", np.count_nonzero(P))
    print("V nonzero:", np.count_nonzero(V))

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
