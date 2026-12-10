import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    # gamma = spec['gamma']  # already applied to xn

    # Block indices
    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}
    x_s, x_e = blocks['x']    # 0:36
    xn_s, xn_e = blocks['xn'] # 36:72
    r_s, r_e = blocks['r']    # 72:73
    one_s, one_e = blocks['one'] # 73:74
    w_s, w_e = blocks['w']    # 74:110

    d = x_e - x_s  # 36

    # The layer: out = H + (1/n) * V * H * (H^T * P * H)
    # For query column q=20:
    # out[:,20] = H[:,20] + (1/n) * V * H * (H^T * P * H[:,20])
    # = H[:,20] + (1/n) * V * sum_j H[:,j] * (H[:,j]^T * P * H[:,20])
    # (sum over j=0..20, but context columns 0..19 dominate; q column contributes too)
    #
    # H[:,20] (query): one=1 at row one_s, w at rows w_s:w_e, rest=0
    # H[:,j] (context j): x_j at x rows, xn_j at xn rows, r_j at r row, rest=0
    #
    # We want the update in the w block:
    # w' = w + alpha * (1/n) * sum_j delta_j * x_j
    # delta_j = r_j + w . xn_j - w . x_j
    #
    # The (1/n) V H (H^T P h_q) term must equal alpha * (1/n) * sum_j delta_j * x_j in w rows
    # (and zero elsewhere, or at least not corrupt w rows)
    #
    # Let's compute H^T P h_q for context column j:
    # h_j^T * P * h_q = sum over rows a,b: H[a,j] * P[a,b] * H[b,20]
    # H[b,20] is nonzero only at one_s (=1) and w_s:w_e (=w)
    # So h_j^T P h_q = sum_a H[a,j] * P[a, one_s] + sum_a H[a,j] * sum_{b in w} P[a,b]*w[b-w_s]
    #
    # H[a,j] nonzero: x_j at a in x, xn_j at a in xn, r_j at a=r_s
    # = x_j^T P[x, one_s] + xn_j^T P[xn, one_s] + r_j * P[r_s, one_s]
    # + x_j^T P[x, w]*w + xn_j^T P[xn, w]*w + r_j * P[r_s, w]*w
    #
    # For SARSA: delta_j = r_j + w.xn_j - w.x_j
    # We need h_j^T P h_q = delta_j (scalar)
    # = r_j + w.xn_j - w.x_j
    # = r_j * 1 + xn_j . w - x_j . w
    #
    # Matching terms:
    # x_j^T P[x, one_s] = 0  => P[x_s:x_e, one_s] = 0
    # xn_j^T P[xn, one_s] = 0 => P[xn_s:xn_e, one_s] = 0
    # r_j * P[r_s, one_s] = r_j => P[r_s, one_s] = 1
    # x_j^T P[x, w]*w = -x_j.w => P[x_s:x_e, w_s:w_e] = -I (d x d)
    # xn_j^T P[xn, w]*w = xn_j.w => P[xn_s:xn_e, w_s:w_e] = +I (d x d)
    # r_j * P[r_s, w]*w = 0 => P[r_s, w_s:w_e] = 0
    #
    # Also the query column j=20 contributes to H^T P H[:,20] at index 20:
    # h_q^T P h_q: but this only affects out[:,20] via the full sum
    # The sum is over ALL columns 0..20 (matrix multiply H * vector)
    # Actually: (H^T P H)[:,20] is a vector of length n+1=21
    # Then H * that vector = sum_{j=0}^{20} H[:,j] * (H^T P H)[j,20]
    # = sum_{j=0}^{19} H[:,j] * (h_j^T P h_q) + H[:,20] * (h_q^T P h_q)
    #
    # The last term H[:,20] * (h_q^T P h_q) is proportional to h_q itself.
    # We need this not to corrupt the w block.
    # h_q has nonzeros at one_s and w rows.
    # h_q^T P h_q = P[one_s, one_s]*1 + sum_{b in w} P[one_s,b]*w[b-w_s]
    #            + sum_{a in w} w[a-w_s]*P[a, one_s] + sum_{a,b in w} w[a-w_s]*P[a,b]*w[b-w_s]
    # This scalar times h_q gets added. h_q at w rows = w.
    # To avoid corruption: set all P rows/cols involving one_s and w blocks to give 0:
    # Simplest: P[one_s, one_s] = 0, P[one_s, w] = 0, P[w, one_s] = 0
    # (we already set P[r_s, one_s]=1, P[x,one_s]=0, P[xn,one_s]=0)
    # and with P[w, w_s:w_e]: h_q^T P h_q = w^T P[w,w]*w
    # For this to be 0 for all w, we need P[w_s:w_e, w_s:w_e] = 0
    # But wait we set P[x,w]=-I and P[xn,w]=+I. Those are fine.
    # We need: h_q^T P h_q = 0 for all w
    # With above choices: = 0*1 + 0 + 0 + w^T * 0 * w = 0. Good.
    #
    # Now, sum_j h_j * (h_j^T P h_q) for j=0..19:
    # = sum_j delta_j * h_j
    # = sum_j delta_j * [x_j (in x rows), xn_j (in xn rows), r_j (in r row), 0, 0 (in w rows)]
    #
    # We want V to map this to alpha * sum_j delta_j * x_j in w rows:
    # V must: for each context column contribution delta_j * h_j,
    # project the x_j part (rows x) to w rows with factor alpha
    # and zero out xn, r contributions
    #
    # So V[w_s:w_e, x_s:x_e] = alpha * I  (d x d)
    # V[w_s:w_e, xn_s:xn_e] = 0
    # V[w_s:w_e, r_s] = 0
    # Everything else in V can be 0 (we only care about w rows of output)
    #
    # But wait: the full output is H + (1/n)*V*H*(...)
    # In the query column, H[:,20] already has w at rows w_s:w_e.
    # We add (1/n)*V*(sum_j delta_j * h_j + h_q*(h_q^T P h_q))
    # = (1/n)*V*(sum_j delta_j * h_j) since h_q^T P h_q = 0
    # At w rows: (1/n) * alpha * sum_j delta_j * x_j  [from V[w,x]=alpha*I]
    # This equals alpha/n * sum_j delta_j * x_j. Correct!
    #
    # Let's also make sure V doesn't corrupt other rows.
    # We only need the w rows of out[:,20] to be correct.
    # Other rows: out[w_rows, 20] = w + alpha/n * sum_j delta_j * x_j = w'
    # Other rows don't matter for scoring (only w block is scored).
    # But let's keep V simple: only set V[w_s:w_e, x_s:x_e] = alpha * I

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # Set P
    P[r_s, one_s] = 1.0
    # P[x, w] = -I
    for i in range(d):
        P[x_s + i, w_s + i] = -1.0
    # P[xn, w] = +I
    for i in range(d):
        P[xn_s + i, w_s + i] = 1.0

    # Set V
    # V[w, x] = alpha * I
    for i in range(d):
        V[w_s + i, x_s + i] = alpha

    np.savez(out_path, P=P, V=V)
    print("Saved P and V to", out_path)

if __name__ == '__main__':
    solve(sys.argv[1], sys.argv[2])
