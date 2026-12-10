import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]

    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}

    one_s, one_e = blocks["one"]
    x_s, x_e = blocks["x"]
    xn_s, xn_e = blocks["xn"]
    r_s, r_e = blocks["r"]
    w_s, w_e = blocks["w"]

    d = x_e - x_s

    # P: want h_j^T @ P @ h_n = delta_j = r_j + xn_j.w - x_j.w
    # h_n has 1 at row one_s=0, w at rows w_s:w_e, zeros elsewhere
    # h_j has x_j at x_s:x_e, xn_j at xn_s:xn_e, r_j at r_s
    # So set:
    #   P[r_s, one_s] = 1   => r_j * 1 = r_j
    #   P[xn_s+k, w_s+k] = 1 for k in 0..d-1  => xn_j . w
    #   P[x_s+k, w_s+k] = -1 for k in 0..d-1  => -x_j . w
    # For query col: h_n[x:]=0, h_n[xn:]=0, h_n[r]=0 so h_n^T P h_n = 0

    P = np.zeros((D, D), dtype=np.float64)
    P[r_s, one_s] = 1.0
    for k in range(d):
        P[xn_s + k, w_s + k] = 1.0
        P[x_s + k, w_s + k] = -1.0

    # V: map x-block to w-block with factor alpha
    # H @ delta_vec = sum_j delta_j * h_j (j=0..n-1)
    # x-block of that = sum_j delta_j * x_j
    # V[w_s+k, x_s+k] = alpha => w-block gets alpha * sum_j delta_j * x_j

    V = np.zeros((D, D), dtype=np.float64)
    for k in range(d):
        V[w_s + k, x_s + k] = alpha

    np.savez(out_path, P=P, V=V)
    print("Saved P shape", P.shape, "V shape", V.shape)

if __name__ == "__main__":
    solve(sys.argv[1], sys.argv[2])
