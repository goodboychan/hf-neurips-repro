import sys, json
import numpy as np

def main():
    spec_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec['D']
    n = spec['n']
    alpha = spec['alpha']
    gamma = spec['gamma']
    normalization = spec.get('normalization', 'mean')
    next_features = spec.get('next_features', 'discounted')

    blocks = {b['name']: (b['start'], b['stop']) for b in spec['blocks']}

    x_start, x_stop = blocks['x']
    xn_start, xn_stop = blocks['xn']
    r_start, r_stop = blocks['r']
    one_start, one_stop = blocks['one']
    w_start, w_stop = blocks['w']

    d = x_stop - x_start
    assert (w_stop - w_start) == d
    assert (xn_stop - xn_start) == d

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # c_xn: coefficient applied to xn in the TD error.
    # if next_features == 'raw', xn holds raw next-features, update multiplies by gamma
    # if next_features == 'discounted', xn already includes gamma, used as-is
    if next_features == 'raw':
        c_xn = gamma
    else:
        c_xn = 1.0

    # P blocks
    P[r_start:r_stop, one_start:one_stop] = 1.0
    P[x_start:x_stop, w_start:w_stop] = -np.eye(d)
    P[xn_start:xn_stop, w_start:w_stop] = c_xn * np.eye(d)

    # normalization factor: layer always divides by n internally.
    # if spec normalization == 'sum', we need to cancel that 1/n by multiplying by n.
    if normalization == 'sum':
        norm_factor = float(n)
    else:
        norm_factor = 1.0

    V[w_start:w_stop, x_start:x_stop] = alpha * norm_factor * np.eye(d)

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))

if __name__ == '__main__':
    main()
