import numpy as np
import json
import sys

def main():
    # Parse input
    spec_json = sys.argv[1]
    out_npz = sys.argv[2]
    
    # Load spec
    spec = json.load(open(spec_json))
    
    # Extract parameters
    d = spec["d"]
    m = spec.get("m", 0)
    n = spec["n"]
    D = spec["D"]
    alpha = spec["alpha"]
    beta = spec["beta"]
    gamma = spec["gamma"]
    next_features = spec["next_features"]
    normalization = spec["normalization"]
    
    # Define block map: name -> (start, stop)
    blocks = spec["blocks"]
    block_map = {}
    for b in blocks:
        block_map[b["name"]] = (b["start"], b["stop"])
    
    # Create D x D matrices P and V, initialized to 0
    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)
    
    # Get block indices
    start, stop = block_map["xn"]
    xn_rows = slice(start, stop)
    start, stop = block_map["one"]
    one_rows = slice(start, stop)
    start, stop = block_map["w"]
    w_rows = slice(start, stop)
    start, stop = block_map["x"]
    x_rows = slice(start, stop)
    start, stop = block_map["g"]
    g_rows = slice(start, stop)
    start, stop = block_map["r"]
    r_rows = slice(start, stop)
    start, stop = block_map["lam"]
    lam_rows = slice(start, stop)
    
    # For P: we want attention scores to be δ_j
    # δ_j = r_j + γ * (w · xn_j) - w · x_j
    
    # P[x, w] = -I_d  --> contributes -w · x_j to attention score
    # P[xn, w] = I_d  --> contributes w · xn_j to attention score (times γ)
    # P[r, one] = 1    --> contributes r_j to attention score
            
    # Now set the appropriate entries in P
    # P[x, w]: subtract w from x attention
    x_to_w = np.arange(d)
    P[x_rows, w_rows] = -np.eye(d)
    
    # P[xn, w]: add w from xn
    xn_to_w = np.arange(d)
    P[xn_rows, w_rows] = np.eye(d)
    
    # P[r, one]: add r_j
    r_to_one = np.array([0])  # only one row
    P[r_rows, one_rows] = 1.0
    
    # For V: we want to add (1/n) * Σ_j δ_j * g_j to lam, and (1/n) * Σ_j δ_j * x_j to w
    # actor-critic update: 
    #   λ' = λ + α * (1/n) * Σ_j δ_j * g_j
    #   w' = w + β * (1/n) * Σ_j δ_j * x_j
    
    # V[w, x] = β * I_d  --> adds (1/n) * Σ_j δ_j * x_j to w
    # V[lam, g] = α * I_m  --> adds (1/n) * Σ_j δ_j * g_j to lam
    
    # Set V elements
    # V[w, x]: β times identity
    V[w_rows, x_rows] = beta * np.eye(d)
    
    # V[lam, g]: α times identity
    V[lam_rows, g_rows] = alpha * np.eye(m)
    
    # All other entries of P and V are zero
    
    # Ensure all values are finite and within bounds
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(V)):
        raise ValueError("P or V contains non-finite values")
    
    # Check dimensions
    if P.shape != (D, D) or V.shape != (D, D):
        raise ValueError(f"P and V must be (D,D) with D={D}; got {P.shape}, {V.shape}")
    
    # Save to output
    np.savez(out_npz, P=P, V=V)

if __name__ == "__main__":
    main()
