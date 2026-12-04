#!/usr/bin/env python3
"""Reproduce the effective-block measurements from Table 1."""
import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

CODE = Path('/app/code')
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import train as author_train
from model import theoretical_matrices

BUDGETS = (100, 500, 1000, 5000)


def measurements(learned, target):
    # Accumulate in float64 for stable, full-precision reported values.
    l = learned.detach().cpu().to(torch.float64).reshape(-1)
    a = target.detach().cpu().to(torch.float64).reshape(-1)
    dot = torch.dot(l, a).item()
    anorm2 = torch.dot(a, a).item()
    lnorm2 = torch.dot(l, l).item()
    scale = dot / anorm2
    cosine = dot / math.sqrt(lnorm2 * anorm2)
    return cosine, scale


def run_experiment(experiment, seed, root):
    config = author_train.default_config(experiment)
    config['seed'] = seed
    config['tasks'] = 5000
    out = root / experiment
    author_train.train(config, out)

    d, m = config['d'], config['m']
    r = 2 * d + m + 1
    p_star, v_star = theoretical_matrices(
        config['algorithm'], d, m, config['alpha'], config['beta'])
    result = {}
    for k in BUDGETS:
        checkpoint = torch.load(out / f'checkpoint_{k}.pt', map_location='cpu', weights_only=True)
        state = checkpoint['state_dict']
        # One linear head: P12 and the effective (last d+m rows) part of V21.
        p_learned = state['P.0'][:r, r:]
        v_learned = state['V.0'][r + 1:, :r]
        p_target = p_star[:r, r:]
        v_target = v_star[r + 1:, :r]
        cp, sp = measurements(p_learned, p_target)
        cv, sv = measurements(v_learned, v_target)
        result[str(k)] = {
            'cos_P12': cp,
            'cos_V21': cv,
            'scale_P12': sp,
            'scale_V21': sv,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error('--seed must satisfy 0 <= seed < 2^31')

    # Match train.py's command-line default and avoid oversubscribing CPUs.
    torch.set_num_threads(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='table1-', dir='/tmp') as tmp:
        root = Path(tmp)
        data = {
            'seed': args.seed,
            'sarsa': run_experiment('sarsa', args.seed, root),
            'ac': run_experiment('ac', args.seed, root),
        }
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
