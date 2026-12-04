import argparse, json, os, sys, tempfile, shutil
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', tempfile.mkdtemp(prefix='mpl_'))
sys.path.insert(0, '/app/code')
import multiprocessing as mp

KS = (100, 500, 1000, 5000)


def run(args):
    name, seed, out = args
    import torch, numpy as np
    torch.set_num_threads(1)
    from train import default_config, train, load_checkpoint
    from model import theoretical_matrices
    config = default_config(name)
    config['seed'] = seed
    try:
        train(config, out)
    except Exception as e:
        print('training error', name, e, flush=True)
    res = {}
    for K in KS:
        path = os.path.join(out, f'checkpoint_{K}.pt')
        if not os.path.exists(path):
            continue
        model, cfg = load_checkpoint(path)
        r = model.r
        P, V = theoretical_matrices(cfg['algorithm'], cfg['d'], cfg['m'], cfg['alpha'], cfg['beta'])
        pairs = {'P12': (model.P[0][:r, r:], P[:r, r:]),
                 'V21': (model.V[0][r + 1:, :r], V[r + 1:, :r])}
        d = {}
        for key, (L, A) in pairs.items():
            L = L.detach().double().numpy().ravel(); A = A.double().numpy().ravel()
            ip = float(L @ A)
            d['cos_' + key] = ip / (float(np.linalg.norm(L)) * float(np.linalg.norm(A)))
            d['scale_' + key] = ip / float(A @ A)
        res[str(K)] = d
    return name, res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    tmp = tempfile.mkdtemp(prefix=f'repro_{a.seed}_')
    jobs = [(n, a.seed, os.path.join(tmp, n)) for n in ('sarsa', 'ac')]
    ctx = mp.get_context('spawn')
    with ctx.Pool(2) as pool:
        results = dict(pool.map(run, jobs))
    out = {'seed': a.seed, 'sarsa': results['sarsa'], 'ac': results['ac']}
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=2)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
