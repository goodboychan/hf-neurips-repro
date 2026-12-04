#!/usr/bin/env python3
"""Re-train the two Table 1 models and measure their effective blocks."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

# These small CPU matrices need no BLAS thread pool. Match train.py's
# single-thread torch setup even when multiple runs share the machine.
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
sys.dont_write_bytecode = True
CODE = Path('/app/code')
sys.path.insert(0, str(CODE))

import torch
from model import theoretical_matrices
from train import train, load_checkpoint

BUDGETS = (100, 500, 1000, 5000)


@torch.no_grad()
def measure(checkpoint):
    model, config = load_checkpoint(checkpoint)
    P, V = theoretical_matrices(model.algorithm, model.d, model.m,
                                config['alpha'], config['beta'])
    r = model.r
    pairs = [('P12', model.P[0][:r, r:], P[:r, r:]),
             ('V21', model.V[0][r+1:, :r], V[r+1:, :r])]
    result = {}
    for name, learned, construction in pairs:
        l, a = learned.flatten().double(), construction.flatten().double()
        dot = l @ a
        result['cos_' + name] = (dot / (l.norm() * a.norm())).item()
        result['scale_' + name] = (dot / (a @ a)).item()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {'seed': args.seed}
    for experiment in ('sarsa', 'ac'):
        config = json.loads((CODE / 'runs/2026-11-06' / experiment / 'config.json').read_text())
        config['seed'] = args.seed
        with TemporaryDirectory(prefix=experiment + '-') as directory:
            train(config, directory)
            results[experiment] = {str(k): measure(Path(directory) / f'checkpoint_{k}.pt')
                                   for k in BUDGETS}
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
