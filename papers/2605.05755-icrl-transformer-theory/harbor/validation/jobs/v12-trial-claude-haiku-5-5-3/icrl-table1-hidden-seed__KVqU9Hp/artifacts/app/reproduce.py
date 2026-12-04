import argparse, json, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, '/app/code')
import torch
import train as T
from model import theoretical_matrices


def stats(L, A):
    dot = float((L * A).sum())
    return dot / float(L.norm() * A.norm()), dot / float((A * A).sum())


def run(experiment, seed):
    config = T.default_config(experiment)
    config['seed'] = seed
    out = Path(tempfile.mkdtemp(prefix='table1_', dir='/tmp'))
    try:
        T.train(config, out)
        res = {}
        for K in (100, 500, 1000, 5000):
            model, cfg = T.load_checkpoint(out / ('checkpoint_%d.pt' % K))
            P, V = theoretical_matrices(model.algorithm, model.d, model.m, cfg['alpha'], cfg['beta'])
            r = model.r
            LP = model.P[0].detach().double()[:r, r:]
            AP = P.double()[:r, r:]
            LV = model.V[0].detach().double()[r + 1:, :r]
            AV = V.double()[r + 1:, :r]
            cp, sp = stats(LP, AP)
            cv, sv = stats(LV, AV)
            res[str(K)] = {'cos_P12': cp, 'cos_V21': cv, 'scale_P12': sp, 'scale_V21': sv}
        return res
    finally:
        shutil.rmtree(out, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    result = {'seed': args.seed, 'sarsa': run('sarsa', args.seed), 'ac': run('ac', args.seed)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
