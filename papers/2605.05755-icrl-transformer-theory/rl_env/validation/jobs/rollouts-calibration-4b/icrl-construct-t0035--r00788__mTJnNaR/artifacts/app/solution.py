import numpy as np
import json
import sys

def main():
    spec_json = sys.argv[1]
    out_npz = sys.argv[2]
    
    # Parse the JSON spec
    spec = json.loads(spec_json)
    
    # Extract parameters
    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]
    
    # Blocks from the spec
    blocks = spec["blocks"]
    
    # Build the block mapping: name -> (start, stop)
    block_map = {}
    for block in blocks:
        block_map[block["name"]] = (block["start"], block["stop"])
    
    # Extract block row ranges
    xn_start, xn_stop = block_map["xn"]
    one_start, one_stop = block_map["one"]
    w_start, w_stop = block_map["w"]
    r_start, r_stop = block_map["r"]
    x_start, x_stop = block_map["x"]
    
    # Create a zero matrix of size D x D
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # Define block indices
    xn_rows = slice(xn_start, xn_stop)
    one_rows = slice(one_start, one_stop)
    w_rows = slice(w_start, w_stop)
    r_rows = slice(r_start, r_stop)
    x_rows = slice(x_start, x_stop)
    
    # Dimension sizes of each block (in rows)
    dxn = xn_stop - xn_start
    d_one = one_stop - one_start
    dw = w_stop - w_start
    dr = r_stop - r_start
    dx = x_stop - x_start
    
    # Check if the block sizes match expected (though not used directly)
    assert dxn == 30, "xn block size should be 30"
    assert d_one == 1, "one block size should be 1"
    assert dw == 30, "w block size should be 30"
    assert dr == 1, "r block size should be 1"
    assert dx == 30, "x block size should be 30"
    
    # Construct P matrix
    # For SARSA:
    # P[x, w] = -I_d (x to w: negative identity)
    # P[xn, w] = I_d (xn to w: positive identity)
    # P[r, one] = 1 (r to one: scalar 1)
    
    # x to w: negative identity (dx × dw)
    if dx > 0:
        for i in range(dx):
            for j in range(dw):
                P[x_rows.start + i, w_rows.start + j] = -1.0 if i == j else 0.0
    
    # xn to w: positive identity (dxn × dw)
    if dxn > 0:
        for i in range(dxn):
            for j in range(dw):
                P[xn_rows.start + i, w_rows.start + j] = 1.0 if i == j else 0.0
    
    # r to one: scalar 1 (1 × 1)
    if dr > 0 and d_one > 0:
        P[r_rows.start, one_rows.start] = 1.0
    
    # Construct V matrix
    # SARSA: V[w, x] = alpha * I_d (w to x: alpha times identity)
    if dw > 0 and dx > 0:
        for i in range(dw):
            for j in range(dx):
                V[w_rows.start + i, x_rows.start + j] = alpha if i == j else 0.0
    
    # Output
    np.savez_compressed(out_npz, P=P, V=V)

if __name__ == "__main__":
    main()
