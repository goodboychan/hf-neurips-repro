"""Re-train both paper-v1 models and report signed effective-block fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

CODE = Path('/app/code')
BUDGETS = (100, 500, 1000, 5000)
sys.path.insert(0, str(CODE))


def measure(checkpoint):
    from model import theoretical_matrices
    from train import load_checkpoint

    model, cfg = load_checkpoint(checkpoint)
    P, V = theoretical_matrices(model.algorithm, model.d, model.m,
                                cfg['alpha'], cfg['beta'])
    r = model.r
    result = {}
    for name, learned, construction in (
        ('P12', model.P[0][:r, r:], P[:r, r:]),
        ('V21', model.V[0][r+1:, :r], V[r+1:, :r])
    ):
        l = learned.detach().double().flatten()
        a = construction.double().flatten()
        dot = l.dot(a)
        result['cos_' + name] = (dot / (l.norm() * a.norm())).clamp(-1, 1).item()
        result['scale_' + name] = (dot / a.dot(a)).item()
    return result


def run(algorithm, seed):
    import torch
    from train import default_config, train

    torch.set_num_threads(1)
    config = default_config(algorithm)
    config['seed'] = seed
    with TemporaryDirectory(prefix=f'{algorithm}-') as tmp:
        train(config, tmp)
        return {str(k): measure(Path(tmp) / f'checkpoint_{k}.pt') for k in BUDGETS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    # These small per-window products need no multithreaded BLAS. Keep each
    # algorithm in a separate process so its RNG streams remain independent.
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {alg: pool.submit(run, alg, args.seed) for alg in ('sarsa', 'ac')}
        results = {'seed': args.seed, **{alg: job.result() for alg, job in jobs.items()}}
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
