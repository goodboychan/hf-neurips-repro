import json
import sys
import numpy as np

def solve(spec_path, out_path):
    with open(spec_path) as f:
        spec = json.load(f)

    D = spec["D"]  # 113
    n = spec["n"]  # 40
    alpha = spec["alpha"]  # 0.4
    d = spec["d"]  # 36

    # Parse block positions
    blocks = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}
    r_start, r_stop = blocks["r"]      # 0, 1
    xn_start, xn_stop = blocks["xn"]  # 4, 40
    x_start, x_stop = blocks["x"]    # 40, 76
    one_start, one_stop = blocks["one"]  # 76, 77
    w_start, w_stop = blocks["w"]    # 77, 113

    # Sizes
    xn_size = xn_stop - xn_start  # 36
    x_size = x_stop - x_start    # 36
    w_size = w_stop - w_start    # 36

    # The query column h_q has:
    #   one=1 at row one_start (76)
    #   w at rows w_start:w_stop (77:113)
    #   zeros elsewhere
    #
    # We want h_j^T * (P * h_q) = delta_j = r_j + w^T xn_j - w^T x_j
    #
    # P * h_q: contributes from col one_start (value 1) and cols w_start:w_stop (values w)
    # We need:
    #   (P*h_q)[r_start] = 1  => P[r_start, one_start] = 1
    #   (P*h_q)[xn_start:xn_stop] = w  => P[xn_start:xn_stop, w_start:w_stop] = I
    #   (P*h_q)[x_start:x_stop] = -w  => P[x_start:x_stop, w_start:w_stop] = -I
    #
    # Then h_j^T * (P*h_q) = r_j*1 + xn_j^T*w - x_j^T*w = delta_j  (checkmark)
    #
    # We want V*(sum_j h_j * delta_j) to give alpha * sum_j delta_j * x_j in w rows
    # So V[w_start:w_stop, x_start:x_stop] = alpha * I
    # (the x block of h_j contains x_j, so multiplying by alpha*I gives alpha*x_j)
    #
    # Note: h_j also has r_j at row 0 and xn_j at rows 4-39, but we only care about
    # the w-block output. We set all other entries of V to 0 to avoid contamination.
    # The query column h_q contributes to H*(H^T*P*H) via the last column index (n=40),
    # but h_q^T * P * h_q is a scalar that also gets included. Let's check:
    # h_q has one=1 at row 76, w at rows 77:113.
    # h_q^T * (P * h_q):
    #   = one * (P*h_q)[76] + w^T * (P*h_q)[77:113]
    #   = 1 * P[76, 76] + w^T * P[77:113, :] * h_q
    # We set P[76, 76] = 0 and P[77:113, :] = 0, so this term = 0. Good.
    # Also V * h_q in w rows:
    #   V[77:113, :] * h_q = V[77:113, 76]*1 + V[77:113, 77:113]*w
    # We set V[77:113, 76] = 0 and V[77:113, 77:113] = 0. Good.

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    # Design P
    # r block: P[r_start, one_start] = 1
    P[r_start, one_start] = 1.0

    # xn block: P[xn_start:xn_stop, w_start:w_stop] = I
    # xn_size should equal w_size = d = 36
    assert xn_size == w_size, f"xn_size={xn_size} != w_size={w_size}"
    P[xn_start:xn_stop, w_start:w_stop] = np.eye(xn_size)

    # x block: P[x_start:x_stop, w_start:w_stop] = -I
    assert x_size == w_size, f"x_size={x_size} != w_size={w_size}"
    P[x_start:x_stop, w_start:w_stop] = -np.eye(x_size)

    # Design V
    # w rows get alpha * x_j contribution
    V[w_start:w_stop, x_start:x_stop] = alpha * np.eye(w_size)

    np.savez(out_path, P=P, V=V)
    print(f"Saved P shape={P.shape}, V shape={V.shape}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} SPEC_JSON OUT_NPZ")
        sys.exit(1)
    solve(sys.argv[1], sys.argv[2])
