"""Score other runs with the task's real checker, to show that the tolerance separates seeds.

Writes validation/discrimination.md and validation/discrimination.json:
  - the reward that seeds 0, 1, 2, 4 of the reproduction (results/ours.json), the authors' saved
    seed-2 run, the printed Table 1 and the oracle runs get, with strict signs (the task's rule)
    and with a joint sign flip of both blocks accepted (for comparison);
  - per cell: the oracle-vs-reference differences, the nearest other run, and the margins to tol.
Run from anywhere:  python3 harbor/tools/discrimination.py
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep tests/ free of __pycache__ (it is the verifier build context)

HARBOR = Path(__file__).resolve().parents[1]
PAPER = HARBOR.parent
TASK = HARBOR / "tasks" / "icrl-table1-seed3"
VALID = HARBOR / "validation"

spec = importlib.util.spec_from_file_location("check", TASK / "tests" / "check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

ALGOS, BUDGETS, QUANTITIES = check.ALGOS, check.BUDGETS, check.QUANTITIES
SRC = {"cos_P12": "cosine_P12", "cos_V21": "cosine_V21", "scale_P12": "scale_P12", "scale_V21": "scale_V21"}
PAPER_TABLE1 = {  # printed cosines (seed 2, three decimals); no scale factors in the paper
    "sarsa": {"100": (0.411, 0.856), "500": (0.980, 0.964), "1000": (0.997, 0.993), "5000": (1.0, 1.0)},
    "ac": {"100": (0.571, 0.934), "500": (0.973, 0.988), "1000": (0.993, 0.995), "5000": (1.0, 1.0)},
}


def from_ours(ours, seed):
    return {"seed": seed, **{a: {K: {q: ours[f"{a}/seed{seed}"][K][SRC[q]] for q in QUANTITIES}
                                 for K in BUDGETS} for a in ALGOS}}


def paper_results():
    return {"seed": 2, **{a: {K: {"cos_P12": p, "cos_V21": v} for K, (p, v) in rows.items()}
                          for a, rows in PAPER_TABLE1.items()}}


def flipped(results, algo):
    out = copy.deepcopy(results)
    for K in BUDGETS:
        for q, v in out.get(algo, {}).get(K, {}).items():
            out[algo][K][q] = -v
    return out


def score(results, reference):
    reward, details = check.grade(results, reference)
    return {**reward, "cells_passed": details["cells_passed"]}


def grade_folded(results, reference):
    """Best score when a joint sign flip of both blocks is accepted, per algorithm."""
    best = results
    for algo in ALGOS:
        cand = flipped(best, algo)
        if score(cand, reference)["reward"] > score(best, reference)["reward"]:
            best = cand
    return score(best, reference)


def main():
    reference = json.loads((TASK / "tests" / "reference.json").read_text())
    ours = json.loads((PAPER / "results" / "ours.json").read_text())
    runs = {}
    for name, path in (("oracle, arm64 Docker (local)", VALID / "oracle_arm64_results.json"),
                       ("oracle, x86 (Modal)", VALID / "oracle_x86_results.json")):
        if path.exists():
            runs[name] = json.loads(path.read_text())
    for s in (0, 1, 2, 4):
        runs[f"reproduction seed {s} (x86)"] = from_ours(ours, s)
    runs["authors' saved run, seed 2 (Apple M5)"] = json.loads(
        (VALID / "authors_seed2_results.json").read_text())
    runs["paper Table 1 as printed (seed 2)"] = paper_results()

    rows, out = [], {}
    for name, res in runs.items():
        strict = score(res, reference)
        folded = grade_folded(res, reference)
        out[name] = {"strict": strict, "sign_folded": folded}
        rows.append(f"| {name} | **{strict['reward']:.3f}** ({int(strict['cells_passed'])}/28) "
                    f"| {strict['sarsa_cos']:.2f} | {strict['sarsa_scale']:.2f} | {strict['ac_cos']:.2f} "
                    f"| {strict['ac_scale']:.2f} | {folded['reward']:.3f} ({int(folded['cells_passed'])}/28) |")

    # Per-cell margins: oracle differences vs the nearest other run (strict signs).
    others = {k: v for k, v in runs.items() if not k.startswith("oracle")}
    oracles = {k: v for k, v in runs.items() if k.startswith("oracle")}
    margin_rows, worst = [], {"cos": [0.0, float("inf")], "scale": [0.0, float("inf")]}
    for cell in reference["cells"]:
        a, K, q, ref, tol = cell["algo"], cell["K"], cell["quantity"], cell["values"][0], cell["tol"]
        odiff = max((abs(r[a][K][q] - ref) for r in oracles.values()), default=float("nan"))
        near_name, near = min(((n, abs(r[a][K][q] - ref)) for n, r in others.items()
                               if q in r.get(a, {}).get(K, {})), key=lambda t: t[1])
        scored = cell["weight"] > 0
        if scored:
            kind = q.split("_")[0]
            worst[kind][0] = max(worst[kind][0], odiff)
            worst[kind][1] = min(worst[kind][1], near)
        margin_rows.append(f"| {a} | {K} | {q} | {ref:+.9f} | {tol:.0e} | {odiff:.1e} | {near:.1e} "
                           f"({near_name.split(' (')[0]}) | {'yes' if scored else 'no'} |")

    md = ["# Discrimination of the seed-3 checker", "",
          "Generated by `tools/discrimination.py` with the task's own `tests/check.py`.", "",
          "## Reward that other runs get", "",
          "Strict signs is the task's rule. The last column accepts a joint sign flip of both blocks",
          "(per algorithm), for comparison only.", "",
          "| run | reward (strict signs) | sarsa_cos | sarsa_scale | ac_cos | ac_scale | reward if joint sign flips were accepted |",
          "|---|---|---|---|---|---|---|", *rows, "",
          "## Per-cell margins", "",
          "`oracle diff` is the largest |oracle - reference| over the oracle runs listed above; `nearest other run`",
          "is the smallest |other run - reference| over the other runs (strict signs).", "",
          f"Scored cells: largest oracle diff {worst['cos'][0]:.1e} (cos), {worst['scale'][0]:.1e} (scale); "
          f"nearest other run {worst['cos'][1]:.1e} (cos), {worst['scale'][1]:.1e} (scale); "
          f"tol {reference['tolerance']['cos']:.0e} (cos), {reference['tolerance']['scale']:.0e} (scale).", "",
          "| algo | K | quantity | reference | tol | oracle diff | nearest other run | scored |",
          "|---|---|---|---|---|---|---|---|", *margin_rows, ""]
    (VALID / "discrimination.md").write_text("\n".join(md))
    (VALID / "discrimination.json").write_text(json.dumps(
        {"rewards": out, "worst": {k: {"oracle_diff": v[0], "nearest_other": v[1]} for k, v in worst.items()}},
        indent=2) + "\n")
    print("\n".join(md[:14 + len(rows)]))
    print(md[-len(margin_rows) - 4])


if __name__ == "__main__":
    main()
