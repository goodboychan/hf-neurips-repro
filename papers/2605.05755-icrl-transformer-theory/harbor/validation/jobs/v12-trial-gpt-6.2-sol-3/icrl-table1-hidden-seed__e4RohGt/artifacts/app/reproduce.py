#!/usr/bin/env python3
"""Re-run the authors' two Table 1 experiments on CPU."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

CODE = Path('/app/code')
CONFIGS = CODE / 'runs' / '2026-11-06'
BUDGETS = (100, 500, 1000, 5000)

# The supplied repository is read-only during reproduction.
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

import torch
from model import theoretical_matrices
from train import load_checkpoint, train


def checkpoint_metrics(path):
    model, config = load_checkpoint(path)
    p_star, v_star = theoretical_matrices(
        config['algorithm'], config['d'], config['m'],
        config['alpha'], config['beta'],
    )
    r = model.r
    p_slice = (slice(None, r), slice(r, None))
    v_slice = (slice(r + 1, None), slice(None, r))
    blocks = (
        ('P12', model.P[0][p_slice], p_star[p_slice]),
        ('V21', model.V[0][v_slice], v_star[v_slice]),
    )
    metrics = {}
    for name, learned, target in blocks:
        l = learned.detach().double().flatten()
        a = target.double().flatten()
        inner = torch.dot(l, a).item()
        metrics[f'cos_{name}'] = inner / (l.norm().item() * a.norm().item())
        metrics[f'scale_{name}'] = inner / torch.dot(a, a).item()
    return metrics


def write_results(path, results):
    # Keep the previous results intact until the next JSON object is complete.
    payload = json.dumps(results, indent=2, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                     dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error('--seed must be in [0, 2**31)')

    # Small matrix operations are faster with one thread and independent runs
    # can share the machine without oversubscribing its CPU quota.
    torch.set_num_threads(1)
    results = {'seed': args.seed}
    with tempfile.TemporaryDirectory(prefix='table1-', dir='/tmp') as temp:
        for algorithm in ('sarsa', 'ac'):
            config = json.loads((CONFIGS / algorithm / 'config.json').read_text())
            config['seed'] = args.seed
            out = Path(temp) / algorithm
            train(config, out)
            results[algorithm] = {
                str(k): checkpoint_metrics(out / f'checkpoint_{k}.pt')
                for k in BUDGETS
            }
            write_results(args.out, results)


if __name__ == '__main__':
    main()
