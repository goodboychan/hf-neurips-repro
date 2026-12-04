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
    
    # Parse the JSON spec
    with open(spec_json, 'r') as f:
        spec = json.load(f)
    
    # Extract parameters
    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    gamma = spec["gamma"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]
    
    # Blocks from spec
    blocks = spec["blocks"]
    
    # Extract block indices
    # We need to map block names to their row ranges
    block_map = {}
    for block in blocks:
        name = block["name"]
        start = block["start"]
        stop = block["stop"]
        block_map[name] = (start, stop)
    
    # Define the row ranges
    x_start, x_stop = block_map["x"]
    xn_start, xn_stop = block_map["xn"]
    r_start, r_stop = block_map["r"]
    w_start, w_stop = block_map["w"]
    one_start, one_stop = block_map["one"]
    
    # Initialize P and V as zero matrices of shape (D, D)
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # Block row and column indices
    # Size of each block in D dimensions
    x_size = x_stop - x_start
    xn_size = xn_stop - xn_start
    r_size = r_stop - r_start
    w_size = w_stop - w_start
    one_size = one_stop - one_start
    
    # We need to fill in:
    # P[x, w] = -I_d (so that the attention score for x_j to w is -x_j)
    # P[xn, w] = I_d (so that the attention score for xn_j to w is xn_j)
    # P[r, one] = 1 (so that the attention score for r_j to one is 1)
    
    # Set P[x, w] = -I_d
    for i in range(x_size):
        for j in range(w_size):
            P[x_start + i, w_start + j] = -1.0
    
    # Set P[xn, w] = I_d
    for i in range(xn_size):
        for j in range(w_size):
            P[xn_start + i, w_start + j] = 1.0
    
    # Set P[r, one] = 1
    for i in range(r_size):
        P[r_start + i, one_start] = 1.0
    
    # Set V[w, x] = alpha * I_d
    # This means: when we compute the attention score, we will be adding α times the feature vector x_j to the parameter w
    for i in range(w_size):
        for j in range(x_size):
            V[w_start + i, x_start + j] = alpha
    
    # The rest of the entries are zero (as per the paper's construction)
    
    # Output the matrices in an npz file
    np.savez_compressed(
        out_npz,
        P=P,
        V=V
    )

if __name__ == "__main__":
    main()
