"""Build tasks/icrl-table1-seed3/tests/reference.json from the reproduction's committed results.

The reference is the seed-3 run of the 2605.05755 reproduction: results/ours.json (keys
"sarsa/seed3" and "ac/seed3"), trained on x86 and re-run bit-for-bit by the clean-room agent.
Run from anywhere:  python3 harbor/tools/make_reference.py
"""

import hashlib
import json
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[2]  # papers/2605.05755-icrl-transformer-theory
OURS = PAPER_DIR / "results" / "ours.json"
OUT = PAPER_DIR / "harbor" / "tasks" / "icrl-table1-seed3" / "tests" / "reference.json"

ALGOS = ("sarsa", "ac")
BUDGETS = ("100", "500", "1000", "5000")
KEYS = {"cos_P12": "cosine_P12", "cos_V21": "cosine_V21",
        "scale_P12": "scale_P12", "scale_V21": "scale_V21"}

# Tolerance policy (see harbor/README.md, "Scoring"). Measured: arm64 oracle vs this x86 reference
# differs by at most 7e-8 (cosines) and 2.4e-6 (scales); float32 cosines differ from float64 by at
# most 2.1e-7 for K <= 1000; the nearest other run (seeds 0, 1, 2, 4, authors' seed 2) is 1.16e-5
# away for cosines (K <= 1000) and 1.7e-3 for scales.
TOL = {"cos": 1e-6, "scale": 1e-4}
# Cosines at K = 5000 are 1 - O(1e-6) for every seed (other runs are within 7e-8 to 5e-6 of the
# reference, about as close as the machine-to-machine and float32 differences): reported, not scored.
UNSCORED = {("5000", "cos_P12"), ("5000", "cos_V21")}


def git(*args):
    return subprocess.run(["git", *args], cwd=PAPER_DIR, capture_output=True, text=True,
                          check=True).stdout.strip()


def main():
    raw = OURS.read_bytes()
    ours = json.loads(raw)
    cells = []
    for algo in ALGOS:
        run = ours[f"{algo}/seed3"]
        for K in BUDGETS:
            for q, src in KEYS.items():
                cells.append({
                    "algo": algo, "K": K, "quantity": q,
                    "values": [run[K][src]],
                    "tol": TOL[q.split("_")[0]],
                    "weight": 0.0 if (K, q) in UNSCORED else 1.0,
                })
    reference = {
        "task": "2605.05755 Table 1, seed 3",
        "source": {
            "file": "papers/2605.05755-icrl-transformer-theory/results/ours.json (keys sarsa/seed3, ac/seed3)",
            "repo": "https://github.com/goodboychan/hf-neurips-repro",
            "file_sha256": hashlib.sha256(raw).hexdigest(),
            "file_last_commit": git("log", "-1", "--format=%H", "--", "results/ours.json"),
            "how_produced": ("run_all.py of the reproduction: author train.py (commit e9ad857a), "
                             "--seed 3, --threads 1, x86_64 AMD EPYC 7R13, Python 3.12.16, "
                             "torch 2.8.0+cpu, numpy 2.0.2; cosines and scales in float64 from "
                             "the saved checkpoints"),
            "confirmed_by": [
                "clean-room re-run (fresh x86 VM, 2026-12-02): all values identical",
                "this task's oracle on linux/arm64 Docker (2026-12-03): within 7e-8 (cos) and 2.4e-6 (scale)",
            ],
        },
        "runs": ["x86_64 reference run (results/ours.json)"],
        "sign_rule": "signed values; a joint sign flip of both blocks is not accepted",
        "tolerance": {"cos": TOL["cos"], "scale": TOL["scale"],
                      "unscored": sorted(f"K={K} {q}" for K, q in UNSCORED)},
        "cells": cells,
    }
    OUT.write_text(json.dumps(reference, indent=2) + "\n")
    scored = sum(c["weight"] > 0 for c in cells)
    print(f"wrote {OUT.relative_to(PAPER_DIR)}: {len(cells)} cells, {scored} scored")


if __name__ == "__main__":
    main()
