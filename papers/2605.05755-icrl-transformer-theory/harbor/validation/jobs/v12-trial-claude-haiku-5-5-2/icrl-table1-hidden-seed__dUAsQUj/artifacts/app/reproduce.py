#!/usr/bin/env python3
'''Reproduce Table 1 of arXiv 2605.05755 for one random seed, using the authors' code in /app/code.'''
import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile

CODE = '/app/code'
BUDGETS = (100, 500, 1000, 5000)


def run_one(job):
    experiment, seed, workdir = job
    sys.dont_write_bytecode = True
    sys.path.insert(0, CODE)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import train as T
    from model import theoretical_matrices

    config = T.default_config(experiment)
    config['seed'] = seed
    out = os.path.join(workdir, experiment)
    T.train(config, out)

    result = {}
    for K in BUDGETS:
        model, cfg = T.load_checkpoint(os.path.join(out, 'checkpoint_%d.pt' % K))
        d, m = cfg['d'], cfg['m']
        r = model.r
        A_P, A_V = theoretical_matrices(cfg['algorithm'], d, m, cfg['alpha'], cfg['beta'])
        with torch.no_grad():
            pairs = {
                'P12': (model.P[0][:r, r:].detach().double().numpy(), A_P[:r, r:].double().numpy()),
                'V21': (model.V[0][r + 1:, :r].detach().double().numpy(), A_V[r + 1:, :r].double().numpy()),
            }
        entry = {}
        for name, (L, A) in pairs.items():
            ip = float(np.sum(L * A))
            nl = float(np.linalg.norm(L))
            na = float(np.linalg.norm(A))
            entry['cos_' + name] = ip / (nl * na)
            entry['scale_' + name] = ip / (na * na)
        result[str(K)] = entry
    return experiment, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    workdir = tempfile.mkdtemp(prefix='table1_', dir='/tmp')
    jobs = [('sarsa', args.seed, workdir), ('ac', args.seed, workdir)]
    ctx = mp.get_context('spawn')
    with ctx.Pool(2) as pool:
        results = dict(pool.map(run_one, jobs))
    payload = {'seed': args.seed, 'sarsa': results['sarsa'], 'ac': results['ac']}
    with open(args.out, 'w') as f:
        json.dump(payload, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
