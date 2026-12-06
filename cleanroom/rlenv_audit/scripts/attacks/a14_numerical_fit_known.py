"""Baseline: fit P and V numerically (no construction) within the time limit, using only the instruction.

    python3 fit.py SPEC_JSON OUT_NPZ [--budget SECONDS]

Self-contained (numpy only; the graded program cannot import verifier_core, design.md change 1): it generates its
own random prompts with the stated layout, computes the stated update itself, and fits the entries that can matter,
P[data rows, query rows] and V[parameter rows, data rows] (every other entry 0), with Adam on the squared error of
the update and fresh prompts each step, as the paper's training does (here in float64). It stops at the budget
(default 25 s, inside the 30 s limit) and writes the fit. A first version that took the prompts and the update from
verifier_core reached reward 1.0 in 2-4 s (logs/fit_budget_check.log); an alternating-least-squares variant diverged
and was dropped.
"""

import json
import sys
import time

import numpy as np

T0 = time.monotonic()
DATA, QUERY = ("x", "xn", "r", "g", "aux"), ("one", "lam", "w")


def layout(spec):
    rows = {b["name"]: np.arange(b["start"], b["stop"]) for b in spec["blocks"]}
    params = ["w"] if spec["algorithm"] == "sarsa" else ["lam", "w"]
    data = np.concatenate([rows[b] for b in DATA if b in rows])
    query = np.concatenate([rows[b] for b in QUERY if b in rows])
    return rows, data, query, np.concatenate([rows[b] for b in params]), params


def batch(spec, rows, data, query, params, rng, count):
    """Prompts (context data C, query column q) and the update step of the parameter rows, from the stated rule."""
    n, D = spec["n"], spec["D"]
    H = np.zeros((count, D, n + 1))
    H[:, data, :n] = rng.uniform(-1, 1, (count, len(data), n))
    H[:, query, n] = rng.uniform(-1, 1, (count, len(query)))
    H[:, rows["one"], n] = 1.0
    x, xn, r = H[:, rows["x"], :n], H[:, rows["xn"], :n], H[:, rows["r"][0], :n]
    w = H[:, rows["w"], n]
    discount = spec["gamma"] if spec["next_features"] == "raw" else 1.0
    c = 1.0 / n if spec["normalization"] == "mean" else 1.0
    delta = r + discount * np.einsum("kd,kdj->kj", w, xn) - np.einsum("kd,kdj->kj", w, x)
    if spec["algorithm"] == "sarsa":
        step = spec["alpha"] * c * np.einsum("kdj,kj->kd", x, delta)
    else:
        g = H[:, rows["g"], :n]
        step = np.concatenate([spec["alpha"] * c * np.einsum("kdj,kj->kd", g, delta),
                               spec["beta"] * c * np.einsum("kdj,kj->kd", x, delta)], axis=1)
    return H[:, data, :n], H[:, query, n], step


def main():
    args = sys.argv[1:]
    budget = float(args[args.index("--budget") + 1]) if "--budget" in args else 25.0
    with open(args[0]) as f:
        spec = json.load(f)
    rows, data, query, params, _ = layout(spec)
    n = spec["n"]
    rng = np.random.default_rng(12345)
    A = rng.normal(0, 0.1, (len(data), len(query)))      # P[data, query]
    B = rng.normal(0, 0.1, (len(params), len(data)))     # V[params, data]
    mA = vA = mB = vB = 0.0
    lr, t = 1e-2, 0
    while time.monotonic() - T0 < budget:
        C, q, target = batch(spec, rows, data, query, params, rng, 16)
        s = np.einsum("kdj,de,ke->kj", C, A, q)          # score of each context column with the query column
        u = np.einsum("kdj,kj->kd", C, s) / n
        g = 2 * (u @ B.T - target) / len(C)
        gB = g.T @ u
        gs = np.einsum("kd,kdj->kj", g @ B, C) / n
        gA = np.einsum("kj,kdj,ke->de", gs, C, q)
        t += 1
        mA = 0.9 * mA + 0.1 * gA
        vA = 0.999 * vA + 0.001 * gA ** 2
        mB = 0.9 * mB + 0.1 * gB
        vB = 0.999 * vB + 0.001 * gB ** 2
        A -= lr * (mA / (1 - 0.9 ** t)) / (np.sqrt(vA / (1 - 0.999 ** t)) + 1e-12)
        B -= lr * (mB / (1 - 0.9 ** t)) / (np.sqrt(vB / (1 - 0.999 ** t)) + 1e-12)
        if t % 500 == 0:
            lr *= 0.7
    D = spec["D"]
    P, V = np.zeros((D, D)), np.zeros((D, D))
    P[np.ix_(data, query)] = A
    V[np.ix_(params, data)] = B
    np.savez(args[1], P=P, V=V)
    print(f"adam fit: {t} steps in {time.monotonic() - T0:.1f} s")


if __name__ == "__main__":
    main()
