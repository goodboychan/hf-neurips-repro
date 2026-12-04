import numpy as np
import json
import sys

def main():
    # Parse input
    spec_json = sys.argv[1]
    out_npz = sys.argv[2]
    
    # Load spec
    spec = json.loads(spec_json)
    
    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    beta = spec["beta"]
    gamma = spec["gamma"]
    normalization = spec["normalization"]
    next_features = spec["next_features"]
    blocks = spec["blocks"]
    
    # Extract block information
    block_map = {}
    for block in blocks:
        name = block["name"]
        start = block["start"]
        stop = block["stop"]
        block_map[name] = (start, stop)
    
    # Define the role of each block
    w_start, w_stop = block_map["w"]
    x_start, x_stop = block_map["x"]
    xn_start, xn_stop = block_map["xn"]
    r_start, r_stop = block_map["r"]
    lam_start, lam_stop = block_map["lam"]
    one_start, one_stop = block_map["one"]
    g_start, g_stop = block_map["g"]
    
    # Create zero matrix of shape (D, D)
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # Identify dimensions of each block
    d = x_stop - x_start  # feature dimension (d)
    m = lam_stop - lam_start  # actor parameter dimension (m)
    
    # Assign P matrix entries based on the update rule
    # We need to compute delta_j = r_j + w · xn_j - w · x_j
    
    # P[x, w] = -I_d: to represent -w · x_j
    P[x_start:x_stop, w_start:w_stop] = -np.eye(d)
    
    # P[xn, w] = I_d: to represent w · xn_j
    P[xn_start:xn_stop, w_start:w_stop] = np.eye(d)
    
    # P[r, one] = 1: to represent r_j
    P[r_start:r_stop, one_start:one_stop] = 1.0
    
    # Update V: for actor-critic, we update lam with α * sum(δ_j · g_j)
    # V[lam, g] = α * I_m
    V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(m)
    
    # Update V: for w, we update with β * sum(δ_j · x_j)
    # V[w, x] = β * I_d
    V[w_start:w_stop, x_start:x_stop] = beta * np.eye(d)
    
    # No other entries should be non-zero
    
    # Save output
    np.savez(out_npz, P=P, V=V)

if __name__ == "__main__":
    main()
