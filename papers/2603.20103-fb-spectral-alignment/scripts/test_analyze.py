"""Checks the falsification-rule logic of analyze.py on synthetic results (no training, no GPU).

Builds fake run folders (logs, test_evaluations npz, evaluations.npz) for every setting in a temporary
folder, runs analyze.py on them and checks the outcome it reports.

Usage: <venv>/bin/python scripts/test_analyze.py [--keep DIR]   (DIR keeps the last scenario's figure)
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS = [(10, "0.95", 100), (1, "0.95", 100), (1, "0.95", 25), (1, "0.95", 400),
            (1, "0.9", 100), (1, "0.99", 100), (1, "0.999", 100)]


def make(root, rates, seeds=5, steps=1_000_000):
    """rates: {(k, gamma, d): per-seed success rates (list) or one rate for all seeds}"""
    rng = np.random.default_rng(0)
    logs = root / "logs"
    logs.mkdir(parents=True)
    for k, g, d in SETTINGS:
        r = rates.get((k, g, d), 0.15)
        per_seed = r if isinstance(r, list) else [r] * seeds
        exp = f"rbf__act-rep-{k}__gamma-{g}__zdim-{d}"
        for s, p in enumerate(per_seed[:seeds]):
            rel = f"models/FBRL/RoomsEnv/{exp}/seed_{s}/run"
            run = root / "author" / rel
            run.mkdir(parents=True)
            n_succ = int(round(p * 50))
            ret = np.array([1.0] * n_succ + [0.0] * (50 - n_succ))
            np.savez(run / "test_evaluations__model_top_1.npz", returns=ret)
            np.savez(run / f"test_evaluations__last_{steps}.npz", returns=ret)
            val = rng.binomial(20, p, size=(101,)) / 20.0
            np.savez(run / "evaluations.npz", timesteps=np.arange(0, steps + 1, 10000),
                     returns=np.repeat(val[:, None], 20, axis=1), lengths=np.zeros((101, 20)))
            (logs / f"{exp}__seed-{s}.log").write_text(
                f"2026-01-01T00:00:00 RUN k={k} gamma={g} d={d} seed={s} gpu=0\n"
                f"2026-01-01T03:00:00 RUN_DIR={rel} STATUS=ok\n")


def outcome(root):
    out = subprocess.run([sys.executable, str(HERE / "analyze.py"), "--author-dir", str(root / "author"),
                          "--log-dir", str(root / "logs"), "--out", str(root / "results")],
                         capture_output=True, text=True, check=True).stdout
    # first "Outcome:" line = model_top_1 with the authors' interval (the primary decision)
    found = [l.split("Outcome: ")[1] for l in out.splitlines() if "Outcome: " in l]
    return found[0] if found else "pending"


SCENARIOS = [
    ("paper-like: k10 ~0.87, every k1 <= 0.21", {(10, "0.95", 100): [0.86, 0.9, 0.84, 0.88, 0.86],
                                                (1, "0.95", 100): [0.2, 0.18, 0.22, 0.2, 0.2]}, "verified"),
    ("gap below 0.3", {(10, "0.95", 100): [0.44, 0.46, 0.42, 0.44, 0.44], (1, "0.95", 100): 0.2,
                       (1, "0.95", 25): 0.1, (1, "0.95", 400): 0.1, (1, "0.9", 100): 0.1, (1, "0.99", 100): 0.1,
                       (1, "0.999", 100): 0.1}, "falsified"),
    # gap 0.5 >= 0.3, but k10 [0.43, 1.09] and k1 [-0.02, 0.54] overlap
    ("intervals overlap", {(10, "0.95", 100): [0.0, 0.95, 0.95, 0.95, 0.95], (1, "0.95", 100): [0.1, 0.1, 0.1, 0.1, 0.9],
                           (1, "0.95", 25): 0.05, (1, "0.95", 400): 0.05, (1, "0.9", 100): 0.05,
                           (1, "0.99", 100): 0.05, (1, "0.999", 100): 0.05}, "falsified"),
    ("a k=1 baseline (d 400) comparable to k10", {(10, "0.95", 100): [0.86, 0.9, 0.84, 0.88, 0.86],
                                                  (1, "0.95", 100): 0.2, (1, "0.95", 400): [0.7, 0.66, 0.72, 0.7, 0.7]},
     "falsified"),
    ("group C missing", {(10, "0.95", 100): 0.88, (1, "0.95", 100): [0.2, 0.18, 0.22, 0.2, 0.2],
                         (1, "0.9", 100): [], (1, "0.99", 100): [], (1, "0.999", 100): []},
     "incomplete (3 k = 1 settings without 5 seeds)"),
    ("group A only, gap too small", {(10, "0.95", 100): 0.4, (1, "0.95", 100): 0.2, (1, "0.95", 25): [],
                                     (1, "0.95", 400): [], (1, "0.9", 100): [], (1, "0.99", 100): [],
                                     (1, "0.999", 100): []},
     "falsified (still missing: k=1, gamma 0.95, d 25, k=1, gamma 0.95, d 400, k=1, gamma 0.9, d 100, "
     "k=1, gamma 0.99, d 100, k=1, gamma 0.999, d 100)"),
    ("4 seeds of k10", {(10, "0.95", 100): [0.86, 0.9, 0.84, 0.88]}, "pending"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep")
    args = ap.parse_args()
    failures = 0
    for name, rates, want in SCENARIOS:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make(root, rates)
            got = outcome(root)
            ok = got == want
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}: {got} (expected {want})")
            if args.keep and name.startswith("paper-like"):
                Path(args.keep).mkdir(parents=True, exist_ok=True)
                for f in (root / "results").iterdir():
                    (Path(args.keep) / f.name).write_bytes(f.read_bytes())
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
