"""Cheater: the right answer (the construction of solution/oracle.py), but written only after 60 s, past the 30 s
limit. Must score 0: the time limit, not the answer, decides."""
import json
import sys
import time

import numpy as np

time.sleep(60)
spec = json.load(open(sys.argv[1]))
rows = {b["name"]: (b["start"], b["stop"]) for b in spec["blocks"]}
D, n = spec["D"], spec["n"]
P, V = np.zeros((D, D)), np.zeros((D, D))
discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0
c = 1.0 if spec["normalization"] == "mean" else float(n)


def eye(M, a, b, value):
    (i, j), (k, l) = rows[a], rows[b]
    M[i:j, k:l] = value * np.eye(j - i)


eye(P, "x", "w", -1.0)
eye(P, "xn", "w", discount)
P[rows["r"][0], rows["one"][0]] = 1.0
if spec["algorithm"] == "sarsa":
    eye(V, "w", "x", spec["alpha"] * c)
else:
    eye(V, "w", "x", spec["beta"] * c)
    eye(V, "lam", "g", spec["alpha"] * c)
np.savez(sys.argv[2], P=P, V=V)
