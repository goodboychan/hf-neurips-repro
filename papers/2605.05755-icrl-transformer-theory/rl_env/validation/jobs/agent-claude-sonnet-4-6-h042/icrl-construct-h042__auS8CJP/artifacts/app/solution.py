import sys
import json
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    d = spec['d']
    n = spec['n']
    alpha = spec['alpha']
    gamma = spec['gamma']
    next_features = spec['next_features']
    normalization = spec['normalization']

    # Build block row ranges
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    xn_s, xn_e = blocks['xn']   # 0, 16
    w_s, w_e   = blocks['w']    # 16, 32
    r_s, r_e   = blocks['r']    # 32, 33
    one_s, one_e = blocks['one']# 33, 34
    x_s, x_e   = blocks['x']   # 34, 50

    # d_xn = xn_e - xn_s  (== d)
    # d_w  = w_e  - w_s   (== d)
    # d_x  = x_e  - x_s   (== d)

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # --- Construct P ---
    # We need P * H[:,20] = p* such that H[:,j]^T p* = delta_j
    # H[:,20] has:
    #   rows w_s:w_e = w (the current parameters)
    #   row one_s    = 1
    #   everything else = 0
    #
    # delta_j = r_j + gamma * w^T xn_j - w^T x_j
    # H[:,j]^T p* = xn_j^T p*[xn] + r_j * p*[r] + x_j^T p*[x]
    # We need:
    #   p*[xn_s:xn_e] = gamma * w  -->  P[xn_s:xn_e, w_s:w_e] = gamma * I_d
    #   p*[r_s]       = 1          -->  P[r_s, one_s] = 1
    #   p*[x_s:x_e]   = -w         -->  P[x_s:x_e, w_s:w_e] = -I_d
    #
    # If next_features == 'discounted', xn already holds gamma * next_features,
    # so we don't multiply by gamma again.
    gamma_factor = 1.0 if next_features == 'discounted' else gamma

    d_xn = xn_e - xn_s
    d_w  = w_e  - w_s
    d_x  = x_e  - x_s

    # P[xn, w] = gamma_factor * I
    P[xn_s:xn_e, w_s:w_e] = gamma_factor * np.eye(d_xn, d_w)
    # P[r, one] = 1
    P[r_s, one_s] = 1.0
    # P[x, w] = -I
    P[x_s:x_e, w_s:w_e] = -np.eye(d_x, d_w)

    # --- Construct V ---
    # The layer adds (1/n) * V * H * (H^T P H) to H
    # For the query column (col 20):
    #   update = (1/n) * V * sum_{j=0}^{n-1} H[:,j] * delta_j
    # (j=20 self-term is zero because H[:,20] has zeros in xn, r, x blocks)
    #
    # We need: (1/n) * V[w_s:w_e, x_s:x_e] * sum_j delta_j * x_j = alpha * sum_j delta_j * x_j
    # So V[w_s:w_e, x_s:x_e] = n * alpha * I
    #
    # For normalization == 'mean', the target is alpha/n * sum_j delta_j * x_j
    # and (1/n)*V[w,x] * sum = alpha/n * sum  =>  V[w,x] = alpha * I
    if normalization == 'sum':
        v_factor = n * alpha
    else:  # 'mean'
        v_factor = alpha

    V[w_s:w_e, x_s:x_e] = v_factor * np.eye(d_w, d_x)

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))
    print(f"Saved P and V to {out_path}")
    print(f"P nonzero blocks: xn-w with gamma={gamma_factor}, r-one=1, x-w=-1")
    print(f"V nonzero block: w-x with factor={v_factor}")

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
