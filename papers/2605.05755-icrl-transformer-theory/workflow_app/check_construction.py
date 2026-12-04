"""Does a transformer whose weights are the paper's P* and V* carry out the classical update? (No training.)

    python check_construction.py [--workers N] [--sarsa-tasks 100] [--ac-tasks 20]

The constructed transformer is the authors' model.Transformer, built by train.make_model from a checkpoint's own config
(algorithm, d, m, activation, heads), with its one head set to P[0] = P* and V[0] = V* from
model.theoretical_matrices(algorithm, d, m, alpha, beta) (zeros in the unconstrained entries). The author files are
imported unchanged.

Prompts: the in-context runs of the app (core._in_context) on the committed test MDPs: config of the K = 5000
checkpoint of each training seed (0-4; the seed sets the test MDPs' features), test MDPs 0..N-1, the same task seed,
trajectory stream RandomState(task_seed + 100) and (actor-critic) initial parameter as the learned transformer's run.
Two runs per test MDP, in lockstep from the same start: "constructed" steps with the constructed transformer's own
prediction (what the app would run), "teacher" steps with model.teacher_update. Every prompt of both runs is measured.

On each prompt H (raw = False in every checkpoint, so the transformer's input and the teacher's prompt are the same):
  T32 = teacher_update(H)                          float32, as the app's teacher branch computes it
  C32 = constructed.predict(H)                     float32 constructed transformer
  T64 = teacher_update(H.double())                 float64 (alpha, beta as Python floats)
  C64 = constructed64.predict(H.double())          P*, V* built in float64 (torch default dtype float64 during
                                                   theoretical_matrices), forward in float64
  L32 = learned.predict(H)                         the trained K = 5000 checkpoint of the same seed, for scale
Reported, max over prompts unless noted:
  abs      max_i |C - T|_i
  rel      |C - T|_2 / |T|_2                       relative to the updated parameter
  step     |C - T|_2 / |T - theta|_2               relative to the size of the update (the app's step_error)
  ulp      max_i |C - T|_i / spacing(max_i |T|_i)  in units of one float32 (or float64) step at the output's scale
and as the rounding yardstick, the float32 teacher's own error against float64: |T32 - T64|. The constructed and teacher
runs are also compared over the whole run: whether they sample the same transitions throughout (prompt data, all columns but the parameter
column, within FLIP = 1e-3 of each other), and in those runs the largest data and parameter differences.

Writes logs/check_construction.log (via tee) and logs/check_construction.json.
"""

import argparse
import copy
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def constructed_model(config, dtype=torch.float32):
    """make_model(config) with its one head set to P*, V* (built in `dtype`). make_model's random init is drawn
    inside fork_rng (the global torch stream is restored afterwards) under core.TORCH_RNG_LOCK (no other thread's
    draws in between), as core.constructed_transformer does."""
    import core
    from model import theoretical_matrices
    from train import make_model

    if config["heads"] != 1 or config["activation"] != "linear":
        raise ValueError("the construction is one linear-attention head")
    with core.TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        model = make_model(config)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        P, V = theoretical_matrices(config["algorithm"], config["d"], config["m"], config["alpha"], config["beta"])
    finally:
        torch.set_default_dtype(previous)
    model = model.to(dtype)
    with torch.no_grad():
        model.P[0].copy_(P)
        model.V[0].copy_(V)
    return model.eval()


def _start(config, task, task_index, task_seed, updates):
    """The prompt the learned transformer's run starts from in core._in_context (earlier_draws = 2 * task_index)."""
    from protocol import TrajectoryPrompt
    from train import make_model

    algo = config["algorithm"]
    c = dict(config, horizon=(updates + 2) * config["window"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        make_model(config)
        if algo == "ac":
            for _ in range(config["tasks"] + 2 * task_index):
                torch.rand((config["m"] + config["d"], 1))
        return TrajectoryPrompt(task, c, np.random.RandomState(task_seed + 100), random_init=algo == "ac")


FLIP = 1e-3


def _div(a, b):
    return a / b if b > 0 else float("nan")


@torch.no_grad()
def run_one(args):
    algo, seed, task_index = args
    import core
    from model import teacher_update

    torch.set_num_threads(1)
    learned, config = core.load_checkpoint(core.fetch(core.checkpoint_file(algo, seed, 5000)))
    if config["raw"]:
        raise ValueError("raw prompts: the transformer's input differs from the teacher's prompt")
    c32, c64 = constructed_model(config, torch.float32), constructed_model(config, torch.float64)
    d, m, alpha, beta = config["d"], config["m"], config["alpha"], config["beta"]
    updates = core.UPDATES[algo]
    task, task_seed = core.sample_task(config, task_index)
    prompts = {"constructed": _start(config, copy.deepcopy(task), task_index, task_seed, updates),
               "teacher": _start(config, copy.deepcopy(task), task_index, task_seed, updates)}
    eps32, eps64 = float(np.finfo(np.float32).eps), float(np.finfo(np.float64).eps)
    rows = []  # one row per prompt: the quantities below
    # The prompt data (every column but the parameter column) of the two runs: equal bit for bit, or the same sampled
    # transitions with values that differ in the last bits (actor-critic score rows depend on theta through the
    # behaviour policy), or a different sampled transition (an action or state differs: a gap of order 0.1 or more,
    # since the features are uniform in [-1, 1]; FLIP = 1e-3 separates the two).
    first_bit_diff, first_flip, max_same_gap, max_theta_gap = None, None, 0.0, 0.0
    for t in range(updates):
        steps = {}
        for run, prompt in prompts.items():
            H = prompt.H
            theta = prompt.theta.double()
            T32 = teacher_update(prompt.teacher_H, algo, d, m, alpha, beta)
            C32 = c32.predict(H)
            T64 = teacher_update(prompt.teacher_H.double(), algo, d, m, alpha, beta)
            C64 = c64.predict(H.double())
            L32 = learned.predict(H)
            t32, t64 = T32.double(), T64
            step32, step64 = float((t32 - theta).norm()), float((t64 - theta).norm())
            scale32, scale64 = float(t32.abs().max()), float(t64.abs().max())
            ulp32 = float(np.spacing(np.float32(scale32)))
            ulp64 = float(np.spacing(np.float64(scale64)))
            e32, e64, eT, eL = C32.double() - t32, C64 - t64, t32 - t64, L32.double() - t32
            rows.append([
                float(e32.abs().max()), _div(float(e32.norm()), float(t32.norm())), _div(float(e32.norm()), step32),
                _div(float(e32.abs().max()), ulp32), bool(torch.equal(C32, T32)),
                float(e64.abs().max()), _div(float(e64.norm()), float(t64.norm())), _div(float(e64.norm()), step64),
                _div(float(e64.abs().max()), ulp64), bool(torch.equal(C64, T64)),
                float(eT.abs().max()), _div(float(eT.norm()), step64), _div(float(eT.abs().max()), ulp32),
                float((C32.double() - t64).abs().max()),
                _div(float(eL.norm()), step32),
            ])
            steps[run] = C32 if run == "constructed" else T32
        a, b = prompts["constructed"], prompts["teacher"]
        gap = float((a.H[:, :-1].double() - b.H[:, :-1].double()).abs().max())
        if gap > 0 and first_bit_diff is None:
            first_bit_diff = t
        if first_flip is None:
            if gap > FLIP:
                first_flip = t
            else:
                max_same_gap = max(max_same_gap, gap)
        for run, prompt in prompts.items():
            prompt.step(steps[run])
        if first_flip is None:
            max_theta_gap = max(max_theta_gap, float((a.theta.double() - b.theta.double()).abs().max()))
    return dict(algo=algo, seed=seed, task_index=task_index, rows=np.asarray(rows, dtype=float),
                first_bit_diff=first_bit_diff, first_flip=first_flip, max_same_gap=max_same_gap,
                max_theta_gap=max_theta_gap, final_theta_equal=bool(torch.equal(a.theta, b.theta)),
                final_theta_gap=float((a.theta.double() - b.theta.double()).abs().max()))


COLUMNS = ["abs32", "rel32", "step32", "ulp32", "equal32", "abs64", "rel64", "step64", "ulp64", "equal64",
           "teacher_abs32", "teacher_step32", "teacher_ulp32", "c32_vs_t64_abs", "learned_step32"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--sarsa-tasks", type=int, default=100)
    ap.add_argument("--ac-tasks", type=int, default=20)
    a = ap.parse_args()
    import core

    core.check_author_code()
    print(f"$ python check_construction.py --workers {a.workers} --sarsa-tasks {a.sarsa_tasks} "
          f"--ac-tasks {a.ac_tasks}   ({time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime())})")
    print(f"Python {platform.python_version()}, {platform.machine()}, torch {torch.__version__}, numpy {np.__version__}")
    print(f"Hub dataset {core.HUB_DATASET} at {core.HUB_REVISION}; author code {core.AUTHOR_COMMIT}")
    jobs = [(algo, seed, i) for algo, n in (("sarsa", a.sarsa_tasks), ("ac", a.ac_tasks))
            for seed in core.SEEDS for i in range(n)]
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(run_one, jobs))
    summary = {}
    for algo in core.ALGORITHMS:
        rs = [r for r in results if r["algo"] == algo]
        R = np.concatenate([r["rows"] for r in rs])
        col = {name: R[:, j] for j, name in enumerate(COLUMNS)}
        n_runs = len(rs)
        s = dict(prompts=int(len(R)), runs=n_runs, seeds=list(core.SEEDS),
                 test_mdps=sorted({r["task_index"] for r in rs}), updates_per_run=core.UPDATES[algo])
        for name in COLUMNS:
            if name.startswith("equal"):
                s[name + "_count"] = int(col[name].sum())
            else:
                s[name + "_max"] = float(np.nanmax(col[name]))
                s[name + "_median"] = float(np.nanmedian(col[name]))
        s["runs_data_bit_identical"] = sum(r["first_bit_diff"] is None for r in rs)
        s["runs_same_transitions"] = sum(r["first_flip"] is None for r in rs)
        s["first_flip"] = sorted(r["first_flip"] for r in rs if r["first_flip"] is not None)
        s["max_data_gap_same_transitions"] = max(r["max_same_gap"] for r in rs)
        s["max_theta_gap_same_transitions"] = max(r["max_theta_gap"] for r in rs)
        s["runs_final_theta_equal"] = sum(r["final_theta_equal"] for r in rs)
        same = [r["final_theta_gap"] for r in rs if r["first_flip"] is None]
        s["max_final_theta_gap_same_transitions"] = max(same) if same else None
        summary[algo] = s
        name = {"sarsa": "SARSA", "ac": "actor-critic"}[algo]
        print(f"\n== {name}: {s['prompts']} prompts ({n_runs} runs: seeds 0-4 x test MDPs "
              f"0-{max(s['test_mdps'])}, 2 runs each in lockstep x {s['updates_per_run']} updates)")
        print("constructed transformer against teacher_update on the same prompt:")
        for p in ("32", "64"):
            label = "float32" if p == "32" else "float64"
            print(f"  {label}: max abs {s['abs' + p + '_max']:.2e} (median {s['abs' + p + '_median']:.2e}); "
                  f"max rel to |T| {s['rel' + p + '_max']:.2e}; max rel to the step |T - theta| "
                  f"{s['step' + p + '_max']:.2e} (median {s['step' + p + '_median']:.2e}); max "
                  f"{s['ulp' + p + '_max']:.1f} ulp of max|T| (median {s['ulp' + p + '_median']:.2f}); "
                  f"bit-identical on {s['equal' + p + '_count']}/{s['prompts']} prompts")
        print(f"  yardstick, float32 teacher against float64 teacher: max abs {s['teacher_abs32_max']:.2e}, "
              f"max rel to the step {s['teacher_step32_max']:.2e}, max {s['teacher_ulp32_max']:.1f} float32 ulp")
        print(f"  float32 constructed against float64 teacher: max abs {s['c32_vs_t64_abs_max']:.2e}")
        print(f"  for scale, the learned K = 5000 transformer (same seed) against teacher_update: rel to the step "
              f"median {s['learned_step32_median']:.2e}, max {s['learned_step32_max']:.2e}")
        print(f"closed loop, constructed run against teacher run from the same start (float32):")
        print(f"  the same sampled transitions for the whole run in {s['runs_same_transitions']}/{n_runs} runs"
              + (f"; first update with a different transition in the others: {s['first_flip']}"
                 if s["first_flip"] else ""))
        print(f"  in those runs: largest prompt-data difference {s['max_data_gap_same_transitions']:.2e}, largest "
              f"|theta_constructed - theta_teacher| at any update {s['max_theta_gap_same_transitions']:.2e}; "
              f"prompt data bit-identical for the whole run in {s['runs_data_bit_identical']}/{n_runs}; final "
              f"parameters bit-identical in {s['runs_final_theta_equal']}/{n_runs}")
    elapsed = time.time() - start
    print(f"\n{elapsed:.0f} s with {a.workers} worker(s)")
    (HERE / "logs" / "check_construction.json").write_text(json.dumps(
        dict(summary=summary, elapsed_s=round(elapsed, 1), workers=a.workers, machine=platform.machine(),
             torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
             author_commit=core.AUTHOR_COMMIT, hub_revision=core.HUB_REVISION), indent=1) + "\n")


if __name__ == "__main__":
    main()
