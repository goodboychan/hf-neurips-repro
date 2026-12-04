import numpy as np
import json
import sys

def main():
    spec_json = sys.argv[1]
    out_npz = sys.argv[2]
    
    # Load spec
    spec = json.load(open(spec_json))
    
    D = spec["D"]
    n = spec["n"]
    alpha = spec["alpha"]
    beta = spec["beta"]
    gamma = spec["gamma"]
    normalization = spec["normalization"]
    
    # Get blocks
    blocks = spec["blocks"]
    
    # Map block names to slices
    block_to_slice = {}
    for b in blocks:
        block_to_slice[b["name"]] = (b["start"], b["stop"])
    
    # Extract row ranges for each block
    x_start, x_stop = block_to_slice["x"]
    xn_start, xn_stop = block_to_slice["xn"]
    r_start, r_stop = block_to_slice["r"]
    g_start, g_stop = block_to_slice["g"]
    w_start, w_stop = block_to_slice["w"]
    lam_start, lam_stop = block_to_slice["lam"]
    one_start, one_stop = block_to_slice["one"]
    
    # Initialize P and V as zero matrices
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # Define the block sizes
    d = x_stop - x_start  # features dimension
    m = g_stop - g_start  # actor parameter size
    
    # The paper's construction, adapted to our layout:
    # We want the attention score between context column j and query to be:
    #   δ_j = r_j + w · xn_j - w · x_j
    # So we need:
    #   h_j^T · P · q = δ_j
    # where h_j is the j-th context column, and q is the query vector (has w and lam)
    
    # Sections of the prompt:
    # - x: rows x_start to x_stop - 1 (rows 35-43)
    # - xn: rows xn_start to xn_stop - 1 (rows 26-34)
    # - r: row r_start (row 44)
    # - g: rows g_start to g_stop - 1 (rows 1-15)
    # - one: row one_start (row 25)
    # - w: rows w_start to w_stop - 1 (rows 16-24)
    # - lam: rows lam_start to lam_stop - 1 (rows 45-59)
    
    # We want:
    #   P[x, w] = -I_d   -> w · x_j term with negative sign
    #   P[xn, w] = I_d   -> w · xn_j term with positive sign
    #   P[r, one] = 1    -> r_j term with positive sign (to add r_j to attention score)
    
    # These contributions will be combined into δ_j.
    
    # Set P values:
    # P[x, w] = -I_d
    P[x_start:x_stop, w_start:w_stop] = -np.eye(d)
    
    # P[xn, w] = I_d
    P[xn_start:xn_stop, w_start:w_stop] = np.eye(d)
    
    # P[r, one] = 1
    P[r_start:r_stop, one_start:one_stop] = 1.0
    
    # For actor-critic, we want:
    #   V[w, x] = β · I_d   (to update w with β * δ_j * x_j)
    #   V[lam, g] = α · I_m (to update lam with α * δ_j * g_j)
    
    # Set V values:
    # V[w, x] = β * I_d
    V[w_start:w_stop, x_start:x_stop] = beta * np.eye(d)
    
    # V[lam, g] = α * I_m
    V[lam_start:lam_stop, g_start:g_stop] = alpha * np.eye(m)
    
    # All other entries in P and V are zero (as per specification)
    
    # Final output
    np.savez(out_npz, P=P, V=V)

if __name__ == "__main__":
    main()
