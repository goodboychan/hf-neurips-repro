import json
import numpy as np
import sys

def main():
    # Read input arguments
    if len(sys.argv) != 3:
        print("Usage: python3 solution.py SPEC_JSON OUT_NPZ")
        sys.exit(1)
    
    spec_json = sys.argv[1]
    out_npz = sys.argv[2]
    
    # Load spec JSON
    with open(spec_json, 'r') as f:
        spec = json.load(f)
    
    # Extract parameters
    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    normalization = spec["normalization"]
    next_features = spec["next_features"]
    
    # Blocks: (name, start, stop)
    blocks = spec["blocks"]
    
    # Map block names to indices
    block_map = {block["name"]: (block["start"], block["stop"]) for block in blocks}
    
    # Define row ranges for each block
    x_start, x_stop = block_map["x"]
    w_start, w_stop = block_map["w"]
    xn_start, xn_stop = block_map["xn"]
    one_start, one_stop = block_map["one"]
    r_start, r_stop = block_map["r"]
    
    # Initialize P and V as zero matrices
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # Block dimensions
    d = x_stop - x_start  # number of rows in x (features)
    
    # Constants
    target_d = d
    alpha_val = alpha
    
    # Compute P matrix
    # P[x, w] = -I_d, P[xn, w] = I_d, P[r, one] = 1
    x_rows = slice(x_start, x_stop)
    xn_rows = slice(xn_start, xn_stop)
    w_rows = slice(w_start, w_stop)
    r_row = r_start
    one_row = one_start
    
    # Set P[x, w] = -I_d
    for i in range(d):
        P[x_start + i, w_start + i] = -1.0
    
    # Set P[xn, w] = I_d
    for i in range(d):
        P[xn_start + i, w_start + i] = 1.0
    
    # Set P[r, one] = 1
    P[r_row, one_row] = 1.0
    
    # Compute V matrix
    # SARSA: V[w, x] = alpha * I_d
    for i in range(d):
        V[w_start + i, x_start + i] = alpha_val
    
    # Final output
    np.savez(out_npz, P=P, V=V)

if __name__ == "__main__":
    main()
