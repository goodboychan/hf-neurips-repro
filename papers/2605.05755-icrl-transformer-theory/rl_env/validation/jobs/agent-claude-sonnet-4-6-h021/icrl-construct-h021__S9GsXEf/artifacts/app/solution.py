import sys
import json
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    normalization = spec["normalization"]
    next_features = spec["next_features"]

    # Parse block positions
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    x_start, x_stop = blocks["x"]      # rows 0-30, size d=31
    r_start, r_stop = blocks["r"]      # row 31, size 1
    xn_start, xn_stop = blocks["xn"]  # rows 32-62, size d=31
    w_start, w_stop = blocks["w"]      # rows 66-96, size d=31
    one_start, one_stop = blocks["one"] # row 97, size 1

    d = x_stop - x_start  # = 31

    # The layer computes:
    # out = H + (1/n) * V @ H @ (H.T @ P @ H)
    #
    # Query column h_q: w in rows w_start:w_stop, 1 in rows one_start:one_stop, 0 elsewhere
    #
    # We need (H.T @ P @ h_q)[j] = delta_j for context columns j
    # delta_j = r_j + gamma * xn_j . w - x_j . w
    #
    # Context column j has:
    #   x_j in rows x_start:x_stop
    #   r_j in rows r_start:r_stop
    #   xn_j in rows xn_start:xn_stop
    #   zeros elsewhere
    #
    # So h_j . (P @ h_q) = delta_j
    # We need P @ h_q = vector with:
    #   -w in rows x_start:x_stop  (so x_j . (-w) = -w.x_j)
    #    1 in rows r_start:r_stop  (so r_j * 1 = r_j)
    #   gamma*w in rows xn_start:xn_stop  (so xn_j . (gamma*w) = gamma*w.xn_j)
    #   if next_features == 'raw': multiply by gamma
    #   if next_features == 'discounted': xn already has gamma, use factor 1
    #
    # h_q has w in w_start:w_stop (a d-vector) and 1 in one_start:one_stop
    #
    # P maps:
    #   rows w_start:w_stop of h_q -> rows x_start:x_stop with factor -1
    #   row one_start of h_q -> row r_start with factor 1
    #   rows w_start:w_stop of h_q -> rows xn_start:xn_stop with factor gamma (if raw) or 1 (if discounted)

    P = np.zeros((D, D), dtype=np.float64)

    # P @ h_q should give -w in x block: P[x_start:x_stop, w_start:w_stop] = -I
    P[x_start:x_stop, w_start:w_stop] = -np.eye(d)

    # P @ h_q should give 1 in r block: P[r_start, one_start] = 1
    P[r_start:r_stop, one_start:one_stop] = 1.0

    # P @ h_q should give gamma*w in xn block (if next_features='raw')
    # or w in xn block (if next_features='discounted')
    if next_features == "raw":
        gamma_factor = gamma
    else:
        gamma_factor = 1.0

    P[xn_start:xn_stop, w_start:w_stop] = gamma_factor * np.eye(d)

    # Now V:
    # After computing scores = H.T @ P @ h_q (a vector of length n+1 with delta_j for j=0..n-1, 0 for j=n)
    # H @ scores = sum_j delta_j * h_j
    # This has sum_j delta_j * x_j in rows x_start:x_stop
    #
    # We want (1/n) * V @ (H @ scores) to have alpha * sum_j delta_j * x_j in rows w_start:w_stop
    # (for normalization='sum'; for 'mean' the sum already has 1/n, so factor is alpha*n)
    #
    # (1/n) * V[w_start:w_stop, x_start:x_stop] * (sum_j delta_j * x_j) = alpha * sum_j delta_j * x_j
    # So V[w_start:w_stop, x_start:x_stop] = alpha * n * I (for normalization='sum')
    # For normalization='mean': sum is already divided by n, so we just need alpha*n*I... wait
    # Actually for 'mean': update is (alpha/n)*sum_j delta_j*x_j
    # The layer gives (1/n)*V*(H*scores) = (1/n)*alpha*n*(sum_j delta_j*x_j) = alpha*sum_j delta_j*x_j
    # But for 'mean' we want (alpha/n)*sum_j delta_j*x_j
    # So V[w_start:w_stop, x_start:x_stop] = alpha * I (for normalization='mean')

    V = np.zeros((D, D), dtype=np.float64)

    if normalization == "sum":
        v_factor = alpha * n
    else:  # mean
        v_factor = alpha

    V[w_start:w_stop, x_start:x_stop] = v_factor * np.eye(d)

    np.savez(out_path, P=P, V=V)
    print(f"Saved P and V of shape ({D},{D}) to {out_path}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} SPEC_JSON OUT_NPZ")
        sys.exit(1)
    solve(sys.argv[1], sys.argv[2])
