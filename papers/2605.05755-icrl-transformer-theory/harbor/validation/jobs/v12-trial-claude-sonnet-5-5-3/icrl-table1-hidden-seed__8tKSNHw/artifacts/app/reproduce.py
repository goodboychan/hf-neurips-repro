#!/usr/bin/env python3
'''Re-run the experiment behind Table 1 (arXiv 2605.05755) with the authors' code.'''
import argparse, json, os, subprocess, sys, tempfile, shutil

CODE = '/app/code'
KS = (100, 500, 1000, 5000)


def worker(exp, seed, out):
    sys.path.insert(0, CODE)
    sys.dont_write_bytecode = True
    import torch
    torch.set_num_threads(1)
    import train
    config = train.default_config(exp)
    config['seed'] = seed
    train.train(config, out)


def metrics(out):
    sys.path.insert(0, CODE)
    sys.dont_write_bytecode = True
    import numpy as np
    import torch
    from model import theoretical_matrices
    res = {}
    for K in KS:
        ck = torch.load(os.path.join(out, 'checkpoint_%d.pt' % K), map_location='cpu', weights_only=True)
        c = ck['config']
        d, m, a, b = c['d'], c['m'], c['alpha'], c['beta']
        r = 2 * d + m + 1
        P = ck['state_dict']['P.0'].double().numpy()
        V = ck['state_dict']['V.0'].double().numpy()
        Ps, Vs = theoretical_matrices(c['algorithm'], d, m, a, b)
        Ps, Vs = Ps.double().numpy(), Vs.double().numpy()
        pairs = {'P12': (P[:r, r:], Ps[:r, r:]), 'V21': (V[r + 1:, :r], Vs[r + 1:, :r])}
        e = {}
        for name, (L, A) in pairs.items():
            ip = float((L * A).sum())
            nl, na = float(np.sqrt((L * L).sum())), float(np.sqrt((A * A).sum()))
            e['cos_' + name] = ip / (nl * na)
            e['scale_' + name] = ip / (na * na)
        res[str(K)] = e
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int)
    ap.add_argument('--out')
    ap.add_argument('--worker')
    ap.add_argument('--wout')
    a = ap.parse_args()
    if a.worker:
        worker(a.worker, a.seed, a.wout)
        return
    tmp = tempfile.mkdtemp(prefix='repro_')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    procs = {}
    for exp in ('sarsa', 'ac'):
        wout = os.path.join(tmp, exp)
        procs[exp] = (subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), '--worker', exp, '--seed', str(a.seed), '--wout', wout],
            env=env, cwd=tmp, stdout=subprocess.DEVNULL), wout)
    result = {'seed': a.seed}
    for exp, (p, wout) in procs.items():
        p.wait()
        result[exp] = metrics(wout)
    with open(a.out, 'w') as f:
        json.dump(result, f, indent=2)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
