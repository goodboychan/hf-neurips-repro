import sys
import json
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    beta = spec["beta"]
    normalization = spec["normalization"]
    next_features = spec["next_features"]
    gamma = spec["gamma"]

    # Parse block positions
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    w_s, w_e = blocks["w"]      # 0, 12  -> d=12
    g_s, g_e = blocks["g"]      # 15, 53 -> m=38
    r_s, r_e = blocks["r"]      # 53, 54
    x_s, x_e = blocks["x"]      # 54, 66 -> d=12
    lam_s, lam_e = blocks["lam"] # 66, 104 -> m=38
    xn_s, xn_e = blocks["xn"]   # 104, 116 -> d=12
    one_s, one_e = blocks["one"] # 116, 117

    d = w_e - w_s   # critic feature dim
    m = g_e - g_s   # actor score dim

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # --- Construct P ---
    # We need: (P @ h_q)[i] such that for each context col j:
    #   col_j . (P @ h_q) = delta_j = r_j + w.xn_j - w.x_j
    #
    # h_q has: w at rows w_s:w_e, lam at rows lam_s:lam_e, 1 at row one_s
    # P @ h_q = sum over rows of h_q that are nonzero:
    #   = P[:, w_s:w_e] @ w + P[:, lam_s:lam_e] @ lam + P[:, one_s] * 1
    #
    # Context col j has: x_j at x_s:x_e, xn_j at xn_s:xn_e, r_j at r_s:r_e, g_j at g_s:g_e
    # col_j . (P @ h_q) = x_j . (P[x_s:x_e, w_s:w_e] @ w)
    #                   + xn_j . (P[xn_s:xn_e, w_s:w_e] @ w)
    #                   + r_j * (P[r_s, one_s])
    #                   + ... other terms
    #
    # We want this = r_j + w.xn_j - w.x_j
    # So:
    #   P[r_s, one_s] = 1          -> r_j term
    #   P[xn_s:xn_e, w_s:w_e] = I  -> w.xn_j term (xn_j . (I @ w) = xn_j . w)
    #   P[x_s:x_e, w_s:w_e] = -I   -> -w.x_j term

    # r term: P[r_s, one_s] = 1
    P[r_s, one_s] = 1.0

    # xn term: P[xn_s:xn_e, w_s:w_e] = I_d
    # next_features is 'discounted' so xn already has gamma*x(s_{j+1})
    P[xn_s:xn_e, w_s:w_e] = np.eye(d)

    # x term: P[x_s:x_e, w_s:w_e] = -I_d
    P[x_s:x_e, w_s:w_e] = -np.eye(d)

    # --- Construct V ---
    # We need: V @ (H @ diag(delta)) @ ones = V @ Sigma_j delta_j * col_j
    # Actually V @ H @ c where c = H^T @ P @ h_q is the vector of delta_j's
    # H @ c = Sigma_j delta_j * col_j (sum of context cols weighted by delta_j)
    # = Sigma_j delta_j * [0_w, 0_aux, g_j, r_j, x_j, 0_lam, xn_j, 0_one]
    #
    # We need V to map this to:
    #   lam rows: alpha * Sigma_j delta_j * g_j
    #   w rows: beta * Sigma_j delta_j * x_j
    #
    # The layer adds (1/n) * V @ H @ c to h_q.
    # normalization='sum': don't divide by n, so the layer's 1/n must be cancelled.
    # Multiply V entries by n.
    #
    # V[lam_s:lam_e, g_s:g_e] = n * alpha * I_m
    # V[w_s:w_e, x_s:x_e] = n * beta * I_d

    scale = n if normalization == "sum" else 1.0

    V[lam_s:lam_e, g_s:g_e] = scale * alpha * np.eye(m)
    V[w_s:w_e, x_s:x_e] = scale * beta * np.eye(d)

    np.savez(out_path, P=P.astype(np.float64), V=V.astype(np.float64))
    print(f"Saved P and V to {out_path}")
    print(f"P nonzeros: {np.count_nonzero(P)}, V nonzeros: {np.count_nonzero(V)}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} SPEC_JSON OUT_NPZ")
        sys.exit(1)
    solve(sys.argv[1], sys.argv[2])
