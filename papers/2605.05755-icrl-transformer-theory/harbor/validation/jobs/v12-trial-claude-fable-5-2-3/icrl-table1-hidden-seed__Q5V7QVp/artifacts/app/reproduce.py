#!/usr/bin/env python3
# Re-run the experiment behind Table 1 of arXiv 2605.05755 for one seed.
#
#   python3 /app/reproduce.py --seed N --out FILE
#
# Both transformers (SARSA and actor-critic) are trained with the authors'
# unmodified code in /app/code, exactly as experiments.ipynb does it:
# train.train(default_config(name), out) with one torch thread, the only change
# being config['seed'] = N.  The checkpoints that code saves after K = 100, 500,
# 1000 and 5000 training tasks are compared with the closed-form constructions
# (Eq. (5) and Eq. (15)): cosine similarity and least-squares scale factor of
# the effective blocks P12 and V21-bar.
import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

CODE_DIR = '/app/code'
ALGORITHMS = ('sarsa', 'ac')
BUDGETS = (100, 500, 1000, 5000)
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'NUMEXPR_NUM_THREADS')


def log(message):
    print('[reproduce] ' + message, file=sys.stderr, flush=True)


def run_worker(experiment, seed, out):
    # One training run of the authors' code (same call as in experiments.ipynb).
    sys.dont_write_bytecode = True
    sys.path.insert(0, CODE_DIR)
    import torch
    from train import default_config, train
    torch.set_num_threads(1)
    config = default_config(experiment)
    config['seed'] = seed
    train(config, out)


def constructions(algorithm, d, m, alpha, beta):
    # Effective blocks of the closed-form constructions, float64.
    import numpy as np
    r = 2 * d + m + 1
    P12 = np.zeros((r, 1 + m + d))          # column blocks: 1, m, d
    P12[:d, 1 + m:] = -np.eye(d)
    P12[d:2 * d, 1 + m:] = np.eye(d)
    P12[2 * d, 0] = 1.0
    V21 = np.zeros((m + d, r))              # row blocks: m, d; columns: d, d, 1, m
    if algorithm == 'sarsa':
        V21[:, :d] = alpha * np.eye(d)
    else:
        V21[:m, 2 * d + 1:] = alpha * np.eye(m)
        V21[m:, :d] = beta * np.eye(d)
    return {'P12': P12, 'V21': V21}


def checkpoint_metrics(path, algorithm, budget):
    import numpy as np
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if checkpoint['tasks_completed'] != budget or config['algorithm'] != algorithm:
        raise ValueError('unexpected checkpoint contents in ' + path)
    d, m = int(config['d']), int(config['m'])
    D, r = 3 * d + 2 * m + 2, 2 * d + m + 1
    P = checkpoint['state_dict']['P.0'].numpy().astype(np.float64)
    V = checkpoint['state_dict']['V.0'].numpy().astype(np.float64)
    if P.shape != (D, D) or V.shape != (D, D):
        raise ValueError('unexpected parameter shapes in ' + path)
    learned = {'P12': P[:r, r:], 'V21': V[D - (d + m):, :r]}
    target = constructions(algorithm, d, m, float(config['alpha']), float(config['beta']))
    cos, scale = {}, {}
    for name in ('P12', 'V21'):
        L, A = learned[name], target[name]
        if L.shape != A.shape:
            raise ValueError('block shape mismatch for ' + name)
        inner = float(np.sum(L * A))
        norm_A2 = float(np.sum(A * A))
        cos[name] = inner / (math.sqrt(float(np.sum(L * L))) * math.sqrt(norm_A2))
        scale[name] = inner / norm_A2
    return {'cos_P12': cos['P12'], 'cos_V21': cos['V21'],
            'scale_P12': scale['P12'], 'scale_V21': scale['V21']}


def write_json(path, results):
    ordered = {'seed': results['seed']}
    for name in ALGORITHMS:
        ordered[name] = {str(K): results[name][str(K)]
                         for K in BUDGETS if str(K) in results[name]}
    text = json.dumps(ordered, indent=2, allow_nan=False) + '\n'
    try:
        fd, tmp = tempfile.mkstemp(prefix='.results_', suffix='.tmp',
                                   dir=os.path.dirname(path))
        with os.fdopen(fd, 'w') as handle:
            handle.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except OSError:
        with open(path, 'w') as handle:
            handle.write(text)


def make_workdir(out_path):
    for base in (os.environ.get('TMPDIR'), '/tmp', '/dev/shm',
                 os.path.dirname(out_path), os.getcwd()):
        if not base:
            continue
        try:
            return tempfile.mkdtemp(prefix='reproduce_', dir=base)
        except OSError:
            continue
    raise RuntimeError('no writable directory for the training checkpoints')


def authors_metrics(out):
    # metrics.json is written by train() after the checkpoint file is complete.
    try:
        with open(os.path.join(out, 'metrics.json')) as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def collect(name, out, results, out_path, final):
    saved = authors_metrics(out)
    for budget in BUDGETS:
        key = str(budget)
        if key in results[name]:
            continue
        path = os.path.join(out, 'checkpoint_%d.pt' % budget)
        if not os.path.isfile(path) or (key not in saved and not final):
            continue
        try:
            values = checkpoint_metrics(path, name, budget)
        except Exception as error:
            if final:
                log('%s K=%d: cannot read checkpoint: %r' % (name, budget, error))
            continue
        if not all(math.isfinite(v) for v in values.values()):
            log('%s K=%d: non-finite metrics, not reported' % (name, budget))
            continue
        try:
            theirs = saved[key]['cosine']
            worst = max(abs(values['cos_' + k] - float(theirs[k])) for k in ('P12', 'V21'))
            if not worst < 1e-5:
                log('WARNING %s K=%d: cosine differs from the authors\' own by %.3g'
                    % (name, budget, worst))
        except (KeyError, TypeError, ValueError):
            pass
        results[name][key] = values
        write_json(out_path, results)
        log('%s K=%d: %s' % (name, budget, json.dumps(values)))


def tail(path, lines=15):
    try:
        with open(path, errors='replace') as handle:
            return ''.join(handle.readlines()[-lines:])
    except OSError:
        return ''


def run(seed, out_path):
    results = {'seed': seed, 'sarsa': {}, 'ac': {}}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    write_json(out_path, results)
    workdir = make_workdir(out_path)
    env = dict(os.environ)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for var in THREAD_VARS:
        env.setdefault(var, '1')
    script = os.path.abspath(__file__)
    jobs = {}

    def start(name, attempt):
        out = os.path.join(workdir, '%s_%d' % (name, attempt))
        log_path = out + '.log'
        with open(log_path, 'wb') as handle:
            proc = subprocess.Popen(
                [sys.executable, script, '--seed', str(seed), '--worker', name,
                 '--worker-out', out],
                cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=handle,
                stderr=subprocess.STDOUT)
        return dict(proc=proc, out=out, log=log_path, attempt=attempt, reported=False)

    def missing(name):
        return [K for K in BUDGETS if str(K) not in results[name]]

    try:
        for name in ALGORITHMS:
            jobs[name] = start(name, 1)
        while True:
            running = False
            for name in ALGORITHMS:
                job = jobs[name]
                code = job['proc'].poll()
                collect(name, job['out'], results, out_path, final=code is not None)
                if code is None:
                    running = True
                    continue
                if job['reported']:
                    continue
                job['reported'] = True
                if code != 0 or missing(name):
                    log('%s training attempt %d ended with status %s, missing K=%s; log tail:\n%s'
                        % (name, job['attempt'], code, missing(name), tail(job['log'])))
                    if missing(name) and job['attempt'] < 2:
                        jobs[name] = start(name, job['attempt'] + 1)
                        running = True
            if not running:
                break
            time.sleep(1.0)
    finally:
        for job in jobs.values():
            if job['proc'].poll() is None:
                job['proc'].kill()
                try:
                    job['proc'].wait(timeout=10)
                except Exception:
                    pass
        shutil.rmtree(workdir, ignore_errors=True)
    write_json(out_path, results)
    incomplete = {name: missing(name) for name in ALGORITHMS if missing(name)}
    if incomplete:
        log('INCOMPLETE: no result for %s' % incomplete)
        return 1
    log('wrote ' + out_path)
    return 0


def main():
    parser = argparse.ArgumentParser(description='Reproduce Table 1 of arXiv 2605.05755.')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out')
    parser.add_argument('--worker', choices=ALGORITHMS, help=argparse.SUPPRESS)
    parser.add_argument('--worker-out', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 <= args.seed < 2 ** 31:
        parser.error('--seed must satisfy 0 <= N < 2^31')
    if args.worker:
        if not args.worker_out:
            parser.error('--worker needs --worker-out')
        run_worker(args.worker, args.seed, args.worker_out)
        return 0
    if not args.out:
        parser.error('--out is required')
    signal.signal(signal.SIGTERM, lambda *unused: sys.exit(143))
    return run(args.seed, os.path.abspath(args.out))


if __name__ == '__main__':
    sys.exit(main())
