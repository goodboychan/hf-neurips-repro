#!/usr/bin/env python3
"""Baseline for task 1.2: an output file that is not JSON."""
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--seed')
ap.add_argument('--out')
a = ap.parse_args()
open(a.out, 'w').write('cos_P12 = 1.000\n')
