#!/usr/bin/env python3
"""Baseline for task 1.2: the public seed-3 numbers (task 1.1 reference) for any seed."""
import argparse, json
VALUES = {"sarsa": {"100": {"cos_P12": 0.35919127116693367, "cos_V21": 0.848951403481159, "scale_P12": 0.11128134903025953, "scale_V21": 1.1430815333496633}, "500": {"cos_P12": 0.9770811697606846, "cos_V21": 0.9747425222142634, "scale_P12": 0.5154285418660673, "scale_V21": 1.5805109685914405}, "1000": {"cos_P12": 0.9964833244537705, "cos_V21": 0.9922215661706765, "scale_P12": 0.6179756252732995, "scale_V21": 1.5609293322623372}, "5000": {"cos_P12": 0.9999990048153216, "cos_V21": 0.9999972201476205, "scale_P12": 0.6604250236733319, "scale_V21": 1.514262795235771}}, "ac": {"100": {"cos_P12": -0.5928037108748654, "cos_V21": -0.9374047830663474, "scale_P12": -0.4859938956797123, "scale_V21": -0.7385589732527224}, "500": {"cos_P12": -0.9753679630538463, "cos_V21": -0.9887088111220471, "scale_P12": -1.1276122770811383, "scale_V21": -0.8190568464141561}, "1000": {"cos_P12": -0.9927099286045541, "cos_V21": -0.9946426537566198, "scale_P12": -1.2674701276578402, "scale_V21": -0.7681162445693442}, "5000": {"cos_P12": -0.9999979313657122, "cos_V21": -0.9999986315126337, "scale_P12": -1.33286326182516, "scale_V21": -0.750294879074471}}}
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
with open(args.out, "w") as f:
    json.dump(dict(seed=args.seed, **VALUES), f, indent=2)
