import json, sys
import numpy as np

def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = int(spec['D'])
    n = int(spec['n'])
    gamma = float(spec.get('gamma', 1.0))
    next_features = spec.get('next_features', 'discounted')
    normalization = spec.get('normalization', 'mean')
    alpha = float(spec.get('alpha', 0.0))
    beta = spec.get('beta', None)
    m = int(spec.get('m', 0))

    blocks = {b['name']: (int(b['start']), int(b['stop'])) for b in spec['blocks']}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    x_s, x_e = blocks['x']
    xn_s, xn_e = blocks['xn']
    r_s, r_e = blocks['r']
    one_s, one_e = blocks['one']
    w_s, w_e = blocks['w']
    d = x_e - x_s

    # coefficient multiplying w . xn_j inside delta_j
    # if xn already holds gamma * next_features ("discounted"), use coefficient 1
    # if xn holds raw next features ("raw"), multiply by gamma
    c = 1.0 if next_features == 'discounted' else gamma

    # P encodes delta_j = r_j + c * (w . xn_j) - (w . x_j)
    # via h_i^T P h_q for context column i and query column h_q
    P[r_s:r_e, one_s:one_e] = 1.0
    P[xn_s:xn_e, w_s:w_e] = c * np.eye(xn_e - xn_s, w_e - w_s)
    P[x_s:x_e, w_s:w_e] = -1.0 * np.eye(x_e - x_s, w_e - w_s)

    norm_factor = 1.0 if normalization == 'mean' else float(n)

    # critic coefficient: beta if actor-critic (beta present), else alpha (SARSA)
    critic_coef = float(beta) if beta is not None else alpha

    # V maps S = sum_j delta_j h_j into lam'/w' update rows
    V[w_s:w_e, x_s:x_e] = critic_coef * norm_factor * np.eye(w_e - w_s, x_e - x_s)

    if beta is not None and m > 0 and 'g' in blocks and 'lam' in blocks:
        g_s, g_e = blocks['g']
        lam_s, lam_e = blocks['lam']
        actor_coef = alpha
        V[lam_s:lam_e, g_s:g_e] = actor_coef * norm_factor * np.eye(lam_e - lam_s, g_e - g_s)

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))

if __name__ == '__main__':
    main()
