#!/usr/bin/env python3
"""Rerun the two Table 1 training experiments and measure their effective blocks."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

CODE = Path('/app/code')
SAVED_RUNS = CODE / 'runs' / '2026-11-06'
CHECKPOINTS = (100, 500, 1000, 5000)

sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

import torch
from model import theoretical_matrices
from train import train


def measure(checkpoint, config, construction):
    r = 2 * config['d'] + config['m'] + 1
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
    blocks = (
        ('P12', state['P.0'][:r, r:], construction[0][:r, r:]),
        ('V21', state['V.0'][r + 1:, :r], construction[1][r + 1:, :r]),
    )
    result = {}
    for name, learned, target in blocks:
        learned = learned.flatten().double()
        target = target.flatten().double()
        dot = torch.dot(learned, target).item()
        cosine = dot / (learned.norm().item() * target.norm().item())
        result[f'cos_{name}'] = min(1.0, max(-1.0, cosine))
        result[f'scale_{name}'] = dot / torch.dot(target, target).item()
    return result


def reproduce(algorithm, seed, workdir):
    config = json.loads((SAVED_RUNS / algorithm / 'config.json').read_text())
    config['seed'] = seed
    train(config, workdir)
    construction = theoretical_matrices(
        config['algorithm'], config['d'], config['m'], config['alpha'], config['beta']
    )
    return {
        str(k): measure(workdir / f'checkpoint_{k}.pt', config, construction)
        for k in CHECKPOINTS
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error('--seed must be in [0, 2**31)')

    # Small per-window tensor operations do not benefit from a thread pool.
    torch.set_num_threads(1)
    result = {'seed': args.seed}
    with TemporaryDirectory(prefix='table1-') as workdir:
        for algorithm in ('sarsa', 'ac'):
            result[algorithm] = reproduce(algorithm, args.seed, Path(workdir) / algorithm)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
