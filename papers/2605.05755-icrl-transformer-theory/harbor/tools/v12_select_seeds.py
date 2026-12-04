"""Task 1.2: apply the hidden-seed selection rule fixed in design_v1.2.md and build tests/reference.json.

    python3 harbor/tools/v12_select_seeds.py            # print the table, write validation/v1.2/seed_selection.*
    python3 harbor/tools/v12_select_seeds.py --write    # also write tests/reference.json (x86 values)

Rule (design_v1.2.md, section 2B, committed before any candidate was run; thresholds changed by the
user's decision of 2026-12-04 after no candidate passed the original ones, see design_v1.2.md, Changes):
  candidates = random.Random(20261205).sample(range(1000, 2**31 - 1), 16), in that order;
  a candidate is accepted if, on every scored cell,
    (a) its x86_64 and linux/arm64 runs differ by at most tol / 5 (originally tol / 10), and
    (b) its x86 value is at least 3 tol away (originally 10 tol) from the same cell of seeds 0-4
        (results/ours.json, x86), the authors' saved seed-2 run and the printed Table 1;
  the hidden seeds are the first two accepted candidates in list order (the pair whose later member
  comes first, then the earliest first member) for which at least one (seed, algorithm) pair has
  converged to the negated construction and at least one to the positive one. Sign of a (seed,
  algorithm) pair = sign of its scale_P12 at K = 5000 (scale_V21 has the same sign: their product is
  about 1). Reference values = the x86 run. Also reported, not part of the rule: how far apart the
  two hidden seeds are.
Inputs: validation/v1.2/candidates/{x86,arm64}/seed_<N>.json (tools/v12_candidates.sh).
"""

import argparse
import json
import random
from pathlib import Path

HARBOR = Path(__file__).resolve().parent.parent
PAPER = HARBOR.parent
TASK = HARBOR / "tasks" / "icrl-table1-hidden-seed"
CAND = HARBOR / "validation" / "v1.2" / "candidates"
OUT = HARBOR / "validation" / "v1.2"

CANDIDATES = random.Random(20261205).sample(range(1000, 2**31 - 1), 16)
# The list as first computed (Python 3.12); guards against a change in the random module.
assert CANDIDATES == [31056537, 1558646106, 875843156, 1338396913, 48744969, 40758501, 1366768996,
                      1762033409, 844890997, 950947268, 1967463521, 1217406736, 396034779, 227644668,
                      1125879966, 2105812183], CANDIDATES
ALGOS = ("sarsa", "ac")
BUDGETS = ("100", "500", "1000", "5000")
QUANTITIES = ("cos_P12", "cos_V21", "scale_P12", "scale_V21")
TOL = {"cos": 1e-6, "scale": 1e-4}
LIMIT_SECONDS = 3000
RULES = {"used": {"arch": 5, "other": 3}, "original": {"arch": 10, "other": 10}}  # tol / arch, other * tol
SRC = {"cos_P12": "cosine_P12", "cos_V21": "cosine_V21", "scale_P12": "scale_P12", "scale_V21": "scale_V21"}
PAPER_TABLE1 = {
    "sarsa": {"100": (0.411, 0.856), "500": (0.980, 0.964), "1000": (0.997, 0.993), "5000": (1.0, 1.0)},
    "ac": {"100": (0.571, 0.934), "500": (0.973, 0.988), "1000": (0.993, 0.995), "5000": (1.0, 1.0)},
}


def kind(q):
    return q.split("_")[0]


def scored(K, q):
    return not (K == "5000" and kind(q) == "cos")


CELLS = [(a, K, q) for a in ALGOS for K in BUDGETS for q in QUANTITIES]
SCORED = [c for c in CELLS if scored(c[1], c[2])]


def other_runs():
    ours = json.loads((PAPER / "results" / "ours.json").read_text())
    runs = {f"reproduction seed {s} (x86)": {a: {K: {q: ours[f"{a}/seed{s}"][K][SRC[q]] for q in QUANTITIES}
                                                 for K in BUDGETS} for a in ALGOS} for s in range(5)}
    runs["authors' saved run, seed 2"] = json.loads((HARBOR / "validation" / "authors_seed2_results.json").read_text())
    runs["paper Table 1 as printed"] = {a: {K: {"cos_P12": p, "cos_V21": v} for K, (p, v) in rows.items()}
                                        for a, rows in PAPER_TABLE1.items()}
    return runs


def load(arch, seed):
    p = CAND / arch / f"seed_{seed}.json"
    return json.loads(p.read_text()) if p.exists() else None


def sign(res, algo):
    sp, sv = res[algo]["5000"]["scale_P12"], res[algo]["5000"]["scale_V21"]
    assert (sp > 0) == (sv > 0), ("blocks with opposite signs", algo, sp, sv)
    return "+" if sp > 0 else "-"


def nearest(res, runs):
    """Smallest |res - other| per kind over scored cells, as a multiple of tol, with its source."""
    best = {}
    for a, K, q in SCORED:
        for name, other in runs.items():
            v = other.get(a, {}).get(K, {}).get(q)
            if v is None:
                continue
            d = abs(res[a][K][q] - v) / TOL[kind(q)]
            if kind(q) not in best or d < best[kind(q)][0]:
                best[kind(q)] = (d, f"{name}, {a} K={K} {q}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write tests/reference.json")
    args = ap.parse_args()
    runs = other_runs()
    rows, accepted = [], []
    for seed in CANDIDATES:
        x86, arm = load("x86", seed), load("arm64", seed)
        row = {"seed": seed, "x86": x86 is not None, "arm64": arm is not None}
        if arm is not None:
            row["signs_arm64"] = {a: sign(arm, a) for a in ALGOS}
        if x86 is None or arm is None:
            row["status"] = "not run on both architectures"
            rows.append(row)
            continue
        cross = {k: max(abs(x86[a][K][q] - arm[a][K][q]) for a, K, q in SCORED if kind(q) == k) for k in TOL}
        near = nearest(x86, runs)
        row.update(signs={a: sign(x86, a) for a in ALGOS},
                   cross_arch={k: cross[k] for k in TOL},
                   nearest_other={k: {"tols": round(near[k][0], 1), "where": near[k][1]} for k in TOL})
        for rule, th in RULES.items():
            reasons = [f"(a) x86 vs arm64 {k} differs by {cross[k]:.1e} > {TOL[k] / th['arch']:.0e}"
                       for k in TOL if cross[k] > TOL[k] / th["arch"]]
            reasons += [f"(b) {near[k][1]} is only {near[k][0]:.1f} tol away"
                        for k in TOL if near[k][0] < th["other"]]
            row["status" if rule == "used" else "status_original"] = \
                "accepted" if not reasons else "rejected: " + "; ".join(reasons)
        if row["status"] == "accepted":
            accepted.append((seed, x86))
        rows.append(row)

    chosen = None
    for j in range(1, len(accepted)):
        for i in range(j):
            (s1, r1), (s2, r2) = accepted[i], accepted[j]
            signs = {sign(r, a) for r in (r1, r2) for a in ALGOS}
            apart = min(nearest(r1, {"other": r2}).values())[0]
            if signs == {"+", "-"}:
                chosen = (accepted[i], accepted[j], apart)
                break
        if chosen:
            break

    lines = ["# Task 1.2: hidden-seed selection", "",
             "Generated by `tools/v12_select_seeds.py` with the rule of `design_v1.2.md` (section 2B).",
             "Cross-arch = largest |x86 - arm64| over the 28 scored cells; nearest other = smallest distance",
             "from the x86 value to seeds 0-4, the authors' saved run or the printed Table 1, in tolerances.", "",
             "Rule used: (a) cross-arch <= tol/5 and (b) nearest other >= 3 tol on every scored cell. The rule as",
             "first fixed, (a) tol/10 and (b) 10 tol, accepted none of the first 8 candidates (last column); the",
             "user decided on 2026-12-04, after seeing this table, to use the thresholds above (design_v1.2.md,",
             "*Changes*).", "",
             "| order | seed | x86 | arm64 | signs (sarsa, ac) | cross-arch cos / scale | nearest other cos / scale (tol) | status | status under the original thresholds |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n, row in enumerate(rows, 1):
        sg = row.get("signs") or row.get("signs_arm64")
        sg = f"{sg['sarsa']}, {sg['ac']}" if sg else "-"
        ca = row.get("cross_arch")
        ca = f"{ca['cos']:.1e} / {ca['scale']:.1e}" if ca else "-"
        no = row.get("nearest_other")
        no = f"{no['cos']['tols']} / {no['scale']['tols']}" if no else "-"
        lines.append(f"| {n} | {row['seed']} | {'yes' if row['x86'] else 'no'} | {'yes' if row['arm64'] else 'no'} "
                     f"| {sg} | {ca} | {no} | {row['status']} | {row.get('status_original', '-')} |")
    lines.append("")
    if chosen:
        (s1, r1), (s2, r2), apart = chosen
        lines.append(f"**Hidden seeds: {s1} and {s2}** (signs {s1}: {sign(r1, 'sarsa')}/{sign(r1, 'ac')}, "
                     f"{s2}: {sign(r2, 'sarsa')}/{sign(r2, 'ac')}; the two are at least {apart:.0f} tol apart).")
    else:
        lines.append("**No pair qualifies yet.** Run the next candidates.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "seed_selection.md").write_text("\n".join(lines) + "\n")
    (OUT / "seed_selection.json").write_text(json.dumps({"rows": rows, "chosen": [chosen[0][0], chosen[1][0]]
                                                         if chosen else None}, indent=2) + "\n")
    print("\n".join(lines))

    if args.write:
        if not chosen:
            raise SystemExit("no pair qualifies; reference.json not written")
        refs = {}
        for seed, res in (chosen[0], chosen[1]):
            refs[str(seed)] = {"cells": [{"algo": a, "K": K, "quantity": q, "values": [res[a][K][q]],
                                          "tol": TOL[kind(q)], "weight": 1.0 if scored(K, q) else 0.0}
                                         for a, K, q in CELLS]}
        ref = {
            "task": "2605.05755 Table 1, hidden seeds (task 1.2)",
            "seeds": [chosen[0][0], chosen[1][0]],
            "limit_seconds": LIMIT_SECONDS,
            "tolerance": {"cos": TOL["cos"], "scale": TOL["scale"], "unscored": ["K=5000 cos_P12", "K=5000 cos_V21"]},
            "sign_rule": "signed values; a joint sign flip of both blocks is not accepted",
            "source": {
                "how_produced": "tasks/icrl-table1-hidden-seed/solution/reproduce.py (author train.py at e9ad857a, "
                                "default configuration, --threads 1; float64 cosines and scales from the checkpoints) "
                                "run by tools/v12_candidates.sh in the task's agent image",
                "values": "x86_64 run (Modal, tools/v12_modal_candidates.py): validation/v1.2/candidates/x86/",
                "confirmed_by": "linux/arm64 run (local Docker): validation/v1.2/candidates/arm64/, within tol/5",
                "selection": "rule in design_v1.2.md; table in validation/v1.2/seed_selection.md",
            },
            "references": refs,
        }
        (TASK / "tests" / "reference.json").write_text(json.dumps(ref, indent=2) + "\n")
        print("wrote", TASK / "tests" / "reference.json")


if __name__ == "__main__":
    main()
