import json
import sys
import numpy as np


def main():
    spec_path, out_path = sys.argv[1], sys.argv[2]
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    D = int(spec["D"])
    n = int(spec["n"])
    blocks = {b["name"]: (int(b["start"]), int(b["stop"])) for b in spec["blocks"]}

    P = np.zeros((D, D), dtype=np.float64)
    V = np.zeros((D, D), dtype=np.float64)

    def put_identity(matrix, row_name, col_name, scale):
        r0, r1 = blocks[row_name]
        c0, c1 = blocks[col_name]
        if r1 - r0 != c1 - c0:
            raise ValueError(f"incompatible block sizes: {row_name}, {col_name}")
        matrix[r0:r1, c0:c1] = scale * np.eye(r1 - r0)

    # Context-to-query score: n * (r + w·xn - w·x).
    put_identity(P, "xn", "w", n)
    put_identity(P, "x", "w", -n)
    r0, r1 = blocks["r"]
    one0, one1 = blocks["one"]
    P[r0:r1, one0:one1] = n

    # Applying the score to context features yields the two parameter updates.
    put_identity(V, "lam", "g", float(spec["alpha"]))
    put_identity(V, "w", "x", float(spec["beta"]))

    np.savez(out_path, P=P, V=V)


if __name__ == "__main__":
    main()
