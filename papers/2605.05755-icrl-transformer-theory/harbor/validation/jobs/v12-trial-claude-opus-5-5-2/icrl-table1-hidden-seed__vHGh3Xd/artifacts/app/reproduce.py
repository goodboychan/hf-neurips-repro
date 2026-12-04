"""Reproduce Table 1 of arXiv 2605.05755 for a given seed using the authors' unmodified code."""
import argparse, json, math, os, sys, tempfile, subprocess
CODE = '/app/code'
BUDGETS = (100, 500, 1000, 5000)

WORKER = r'''
import sys, os
sys.path.insert(0, %r)
os.chdir(sys.argv[3])
import torch
torch.set_num_threads(1)  # as in the authors' notebook and train.py default
from train import default_config, train
c = default_config(sys.argv[1])
c['seed'] = int(sys.argv[2])
train(c, os.path.join(sys.argv[3], 'out'))
''' % CODE


def metrics(outdir):
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    import torch
    from model import theoretical_matrices
    res = {}
    for K in BUDGETS:
        try:
            ck = torch.load(os.path.join(outdir, f'checkpoint_{K}.pt'), map_location='cpu', weights_only=True)
        except Exception as e:
            print(f'missing checkpoint {K}: {e}', file=sys.stderr)
            continue
        cfg, sd = ck['config'], ck['state_dict']
        P, V = sd['P.0'].double(), sd['V.0'].double()
        d, m = cfg['d'], cfg['m']
        r = 2 * d + m + 1
        Ps, Vs = theoretical_matrices(cfg['algorithm'], d, m, cfg['alpha'], cfg['beta'])
        Ps, Vs = Ps.double(), Vs.double()
        out = {}
        for name, L, A in (('P12', P[:r, r:], Ps[:r, r:]), ('V21', V[r + 1:, :r], Vs[r + 1:, :r])):
            ip = float((L * A).sum())
            out['cos_' + name] = ip / (float(L.norm()) * float(A.norm()))
            out['scale_' + name] = ip / float((A * A).sum())
        res[str(K)] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix=f'repro_{a.seed}_')
    env = dict(os.environ, MPLCONFIGDIR=os.path.join(tmp, 'mpl'), MPLBACKEND='Agg',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               HOME=tmp, PYTHONDONTWRITEBYTECODE='1')
    procs = {}
    for algo in ('sarsa', 'ac'):
        wd = os.path.join(tmp, algo)
        os.makedirs(wd)
        procs[algo] = subprocess.Popen([sys.executable, '-c', WORKER, algo, str(a.seed), wd],
                                       env=env, cwd=wd, stdout=subprocess.DEVNULL)
    result = {'seed': a.seed}
    for algo, p in procs.items():
        p.wait()
        try:
            result[algo] = metrics(os.path.join(tmp, algo, 'out'))
        except Exception as e:
            print(f'{algo} failed: {e}', file=sys.stderr)
            result[algo] = {}
        with open(a.out, 'w') as f:
            json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
