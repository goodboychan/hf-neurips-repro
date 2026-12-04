#!/usr/bin/env python3
"""Re-run the two Table 1 experiments with a caller-supplied seed."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

# These small CPU matrix operations do not benefit from multithreading.
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

# Keep the authors' tree read-only even when run by its owner.
sys.dont_write_bytecode = True
CODE = Path('/app/code')
RUNS = CODE / 'runs' / '2026-11-06'
sys.path.insert(0, str(CODE))

import torch
from model import theoretical_matrices
from train import load_checkpoint, train

BUDGETS = (100, 500, 1000, 5000)


def checkpoint_metrics(path):
    model, config = load_checkpoint(path)
    p_star, v_star = theoretical_matrices(
        model.algorithm, model.d, model.m, config['alpha'], config['beta']
    )
    r = model.r
    blocks = (
        ('P12', model.P[0][:r, r:], p_star[:r, r:]),
        ('V21', model.V[0][r + 1:, :r], v_star[r + 1:, :r]),
    )
    result = {}
    for name, learned, target in blocks:
        learned = learned.detach().to(torch.float64).flatten()
        target = target.to(torch.float64).flatten()
        inner = torch.dot(learned, target)
        target_squared = torch.dot(target, target)
        cosine = inner / (torch.linalg.vector_norm(learned) * target_squared.sqrt())
        result[f'cos_{name}'] = cosine.clamp(-1, 1).item()
        result[f'scale_{name}'] = (inner / target_squared).item()
    return result


def reproduce(seed):
    result = {'seed': seed}
    with tempfile.TemporaryDirectory(prefix='table1-', dir='/tmp') as workspace:
        for experiment in ('sarsa', 'ac'):
            config = json.loads((RUNS / experiment / 'config.json').read_text())
            config['seed'] = seed
            run_dir = Path(workspace) / experiment
            train(config, run_dir)
            result[experiment] = {
                str(k): checkpoint_metrics(run_dir / f'checkpoint_{k}.pt')
                for k in BUDGETS
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error('--seed must satisfy 0 <= seed < 2**31')
    torch.set_num_threads(1)
    result = reproduce(args.seed)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
