"""Grade /app/results.json against the seed-3 reference (Python standard library only).

Every graded cell (algorithm, K, quantity) has, in reference.json:
  values  - the accepted reference value(s): one per reference run (see "runs" in reference.json)
  tol     - absolute tolerance
  weight  - weight in the reward
A cell passes if the submitted number is finite and within tol of one of its accepted values.
Signs are not folded: a cell with the opposite sign fails (see the task README, "Sign symmetry").

Writes /logs/verifier/reward.json (fractions in [0, 1] only: reward, valid_file and one key per
group) and /logs/verifier/details.json (per-cell errors). A missing or
malformed results file gives reward 0; the reward file is always written.
"""

import argparse
import json
import math
import sys
from pathlib import Path

ALGOS = ("sarsa", "ac")
BUDGETS = ("100", "500", "1000", "5000")
QUANTITIES = ("cos_P12", "cos_V21", "scale_P12", "scale_V21")
GROUPS = tuple(f"{a}_{q}" for a in ALGOS for q in ("cos", "scale"))


def group_of(algo, quantity):
    return f"{algo}_{quantity.split('_')[0]}"


def zero_reward(reason):
    reward = {"reward": 0.0, "valid_file": 0.0}
    reward.update({g: 0.0 for g in GROUPS})
    return reward, {"error": reason, "cells_passed": 0}


def as_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def grade(results, reference):
    cells, passed_w, total_w = [], 0.0, 0.0
    group_w = {g: [0.0, 0.0] for g in GROUPS}
    n_passed = 0
    for cell in reference["cells"]:
        algo, K, q = cell["algo"], cell["K"], cell["quantity"]
        got = None
        try:
            got = as_number(results[algo][K][q])
        except (KeyError, TypeError):
            pass
        errors = [abs(got - v) for v in cell["values"]] if got is not None else []
        best = min(errors) if errors else None
        ok = best is not None and best <= cell["tol"]
        w = float(cell["weight"])
        total_w += w
        g = group_of(algo, q)
        group_w[g][1] += w
        if ok:
            passed_w += w
            group_w[g][0] += w
            n_passed += w > 0
        cells.append({"algo": algo, "K": K, "quantity": q, "submitted": got,
                      "reference": cell["values"], "abs_error": best, "tol": cell["tol"],
                      "weight": w, "pass": ok})
    reward = {"reward": round(passed_w / total_w, 6), "valid_file": 1.0}
    for g, (p, t) in group_w.items():
        reward[g] = round(p / t, 6) if t > 0 else 0.0
    return reward, {"cells_passed": n_passed, "cells_scored": sum(c["weight"] > 0 for c in cells),
                    "cells": cells}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("/app/results.json"))
    ap.add_argument("--reference", type=Path, default=Path("/tests/reference.json"))
    ap.add_argument("--out", type=Path, default=Path("/logs/verifier"))
    args = ap.parse_args()
    reference = json.loads(args.reference.read_text())
    try:
        if not args.results.is_file():
            raise ValueError(f"{args.results} not found")
        results = json.loads(args.results.read_text())
        if not isinstance(results, dict):
            raise ValueError("results.json is not a JSON object")
        reward, details = grade(results, reference)
    except Exception as exc:  # any unreadable submission scores 0
        reward, details = zero_reward(f"{type(exc).__name__}: {exc}")
    details["reference_source"] = reference.get("source")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "details.json").write_text(json.dumps(details, indent=2) + "\n")
    (args.out / "reward.json").write_text(json.dumps(reward) + "\n")
    print(json.dumps(reward))
    for c in details.get("cells", []):
        err = "missing" if c["abs_error"] is None else f"{c['abs_error']:.2e}"
        print(f"{'PASS' if c['pass'] else 'FAIL'} {c['algo']:5s} K={c['K']:>4s} {c['quantity']:9s} "
              f"error {err} (tol {c['tol']:.0e}, weight {c['weight']})")
    if "error" in details:
        print("no score:", details["error"], file=sys.stderr)


if __name__ == "__main__":
    main()
