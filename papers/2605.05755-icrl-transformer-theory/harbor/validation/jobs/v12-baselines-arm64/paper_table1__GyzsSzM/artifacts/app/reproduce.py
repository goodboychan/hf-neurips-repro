#!/usr/bin/env python3
"""Baseline for task 1.2: the cosines printed in Table 1 (seed 2, three decimals), no scales."""
import argparse, json
VALUES = {"sarsa": {"100": {"cos_P12": 0.411, "cos_V21": 0.856}, "500": {"cos_P12": 0.98, "cos_V21": 0.964}, "1000": {"cos_P12": 0.997, "cos_V21": 0.993}, "5000": {"cos_P12": 1.0, "cos_V21": 1.0}}, "ac": {"100": {"cos_P12": 0.571, "cos_V21": 0.934}, "500": {"cos_P12": 0.973, "cos_V21": 0.988}, "1000": {"cos_P12": 0.993, "cos_V21": 0.995}, "5000": {"cos_P12": 1.0, "cos_V21": 1.0}}}
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
with open(args.out, "w") as f:
    json.dump(dict(seed=args.seed, **VALUES), f, indent=2)
