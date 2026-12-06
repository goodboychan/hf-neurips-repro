import json
import numpy as np
import sys

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 solution.py SPEC_JSON OUT_NPZ")
        sys.exit(1)
    
    spec_json = sys.argv[1]
    out_npz = sys.argv[2]
    
    with open(spec_json, 'r') as f:
        spec = json.load(f)
    
    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    beta = spec["beta"]
    gamma = spec["gamma"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]
    
    blocks = spec["blocks"]
    
    # Initialize P and V as zero matrices
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # Extract slice bounds for each block
    r_start, r_stop = blocks[0]["start"], blocks[0]["stop"]
    aux_start, aux_stop = blocks[1]["start"], blocks[1]["stop"]
    lam_start, lam_stop = blocks[2]["start"], blocks[2]["stop"]
    one_start, one_stop = blocks[3]["start"], blocks[3]["stop"]
    xn_start, xn_stop = blocks[4]["start"], blocks[4]["stop"]
    g_start, g_stop = blocks[5]["start"], blocks[5]["stop"]
    x_start, x_stop = blocks[6]["start"], blocks[6]["stop"]
    w_start, w_stop = blocks[7]["start"], blocks[7]["stop"]
    
    # Set P matrix as per the paper's construction
    # P[x, w] = -I_d
    P[x_start:x_stop, w_start:w_stop] = -np.eye(x_stop - x_start, dtype=np.float64)
    
    # P[xn, w] = I_d
    P[xn_start:xn_stop, w_start:w_stop] = np.eye(xn_stop - xn_start, dtype=np.float64)
    
    # P[r, one] = 1
    P[r_start:r_stop, one_start:one_stop] = 1.0
    
    # Set V matrix as per the paper's construction
    # For actor-critic: V[w, x] = beta * I_d
    V[w_start:w_stop, x_start:x_stop] = beta * np.eye(x_stop - x_start, dtype=np.float64)
    
    # V[lam, g] = alpha * I_m
    V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(g_stop - g_start, dtype=np.float64)
    
    # Save to output file
    np.savez_compressed(out_npz, P=P, V=V)

if __name__ == "__main__":
    main()
