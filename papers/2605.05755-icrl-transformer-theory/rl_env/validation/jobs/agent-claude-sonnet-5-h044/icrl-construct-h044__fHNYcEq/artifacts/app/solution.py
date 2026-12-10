import json, sys
import numpy as np

def main():
    spec_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec.get('alpha', 0.0)
    beta = spec.get('beta', 0.0)
    gamma = spec.get('gamma', 0.0)
    next_features = spec.get('next_features', 'raw')
    normalization = spec.get('normalization', 'sum')

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    x_start, x_stop = blocks['x']
    w_start, w_stop = blocks['w']
    r_start, r_stop = blocks['r']
    xn_start, xn_stop = blocks['xn']
    one_start, one_stop = blocks['one']

    d = x_stop - x_start
    assert (w_stop - w_start) == d
    assert (xn_stop - xn_start) == d

    has_actor = 'g' in blocks and 'lam' in blocks and spec.get('m', 0) not in (0, None)

    gamma_factor = gamma if next_features == 'raw' else 1.0
    scale = float(n) if normalization == 'sum' else 1.0

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # P: bilinear form so that H[:,k]^T P H[:,5] = delta_k for context columns k
    for i in range(d):
        P[x_start + i, w_start + i] += -1.0
        P[xn_start + i, w_start + i] += gamma_factor
    # r block assumed size 1
    P[r_start, one_start] += 1.0

    # V: map x-block sum (in v) to w rows, scaled
    for t in range(d):
        V[w_start + t, x_start + t] += scale * beta

    if has_actor:
        g_start, g_stop = blocks['g']
        lam_start, lam_stop = blocks['lam']
        m = g_stop - g_start
        assert (lam_stop - lam_start) == m
        for t in range(m):
            V[lam_start + t, g_start + t] += scale * alpha

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))

if __name__ == '__main__':
    main()
