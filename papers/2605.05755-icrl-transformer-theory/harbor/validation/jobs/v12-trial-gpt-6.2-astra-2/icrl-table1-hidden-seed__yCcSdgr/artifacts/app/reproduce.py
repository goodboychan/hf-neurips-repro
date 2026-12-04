"""Train the two Table 1 models and measure their effective blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile

CODE = Path('/app/code')
BUDGETS = (100, 500, 1000, 5000)


def measure(checkpoint):
    from train import load_checkpoint
    from model import theoretical_matrices
    import torch

    model, c = load_checkpoint(checkpoint)
    P, V = theoretical_matrices(c['algorithm'], c['d'], c['m'], c['alpha'], c['beta'])
    r = model.r
    blocks = [('P12', model.P[0][:r, r:], P[:r, r:]),
              ('V21', model.V[0][r + 1:, :r], V[r + 1:, :r])]
    metrics = {}
    for name, learned, construction in blocks:
        L = learned.detach().reshape(-1).double()
        A = construction.reshape(-1).double()
        dot = torch.dot(L, A)
        metrics['cos_' + name] = (dot / (L.norm() * A.norm())).item()
        metrics['scale_' + name] = (dot / torch.dot(A, A)).item()
    return metrics


def run(algorithm, seed):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CODE))
    import torch
    from train import default_config, train

    torch.set_num_threads(1)
    c = default_config(algorithm)
    c['seed'] = seed
    with tempfile.TemporaryDirectory(prefix='table1-') as tmp:
        train(c, tmp)
        return {str(k): measure(Path(tmp) / f'checkpoint_{k}.pt') for k in BUDGETS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = {a: pool.submit(run, a, args.seed) for a in ('sarsa', 'ac')}
        result = {'seed': args.seed, **{a: job.result() for a, job in jobs.items()}}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
