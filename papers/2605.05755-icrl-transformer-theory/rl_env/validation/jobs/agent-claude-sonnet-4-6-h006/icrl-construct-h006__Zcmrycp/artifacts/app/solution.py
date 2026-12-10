import sys
import json
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    alpha = spec['alpha']
    beta = spec['beta']
    n = spec['n']

    # Parse block positions
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    x_s, x_e = blocks['x']       # 0, 11
    xn_s, xn_e = blocks['xn']    # 12, 23
    one_s = blocks['one'][0]      # 11
    lam_s, lam_e = blocks['lam'] # 23, 27
    r_s = blocks['r'][0]          # 27
    w_s, w_e = blocks['w']        # 28, 39
    g_s, g_e = blocks['g']        # 39, 43

    d = x_e - x_s   # critic feature dim = 11
    m = g_e - g_s   # actor feature dim = 4

    # Build P matrix (D x D)
    # We need P @ q (query col) to produce a vector such that
    # H[:,j].T @ P @ q = delta_j = r_j + w.xn_j - w.x_j
    #
    # H[:,j] has: x_j at rows x_s:x_e, xn_j at rows xn_s:xn_e, r_j at row r_s
    # q has: 1 at row one_s, lam at lam_s:lam_e, w at w_s:w_e
    #
    # So we need:
    # (P@q)[x_s:x_e] = -w  =>  P[x_s:x_e, w_s:w_e] = -I_d
    # (P@q)[xn_s:xn_e] = +w =>  P[xn_s:xn_e, w_s:w_e] = +I_d
    # (P@q)[r_s] = 1        =>  P[r_s, one_s] = 1
    # All other entries of P@q should be 0 (esp at rows of query blocks)
    # to avoid unwanted contribution from query col's self-dot

    P = np.zeros((D, D), dtype=np.float64)
    # x block extracts -w
    P[x_s:x_e, w_s:w_e] = -np.eye(d)
    # xn block extracts +w
    P[xn_s:xn_e, w_s:w_e] = np.eye(d)
    # r row extracts 1 (via the 'one' entry in query col)
    P[r_s, one_s] = 1.0

    # Build V matrix (D x D)
    # After computing A[j] = H[:,j].T @ P @ q = delta_j,
    # H @ A = sum_j delta_j * H[:,j]  (plus A[20]*q but A[20]=0)
    # (H@A)[g_s:g_e] = sum_j delta_j * g_j  -> goes to lam with factor alpha
    # (H@A)[x_s:x_e] = sum_j delta_j * x_j  -> goes to w with factor beta
    # The (1/n) factor is already in the layer formula
    # So V[lam_s:lam_e, g_s:g_e] = alpha * I_m
    #    V[w_s:w_e, x_s:x_e] = beta * I_d

    V = np.zeros((D, D), dtype=np.float64)
    V[lam_s:lam_e, g_s:g_e] = alpha * np.eye(m)
    V[w_s:w_e, x_s:x_e] = beta * np.eye(d)

    np.savez(out_path, P=P, V=V)
    print(f"Saved P and V of shape ({D},{D}) to {out_path}")
    print(f"P nonzero blocks: x->w (-I), xn->w (+I), r->one (1)")
    print(f"V nonzero blocks: lam<-g (alpha={alpha}), w<-x (beta={beta})")

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
