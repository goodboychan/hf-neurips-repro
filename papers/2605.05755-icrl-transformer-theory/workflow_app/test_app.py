"""Correctness test of the workflow app against the committed results of the 2605.05755 reproduction.

    python test_app.py [--workers N] [--quick]

1. The author files in author_code/ are the files at the pinned commit (SHA-256, and byte comparison with the
   ../external/author-code checkout when it exists at that commit).
2. Every input is downloaded at the pinned Hub revision and matches its SHA-256 (core.load_all).
3. Closed loop, K = 5000 checkpoints (2 algorithms x 5 seeds), each committed test MDP (all 100; --quick: 0 and 1).
   Three sets of rows are compared, each point of the transformer and teacher curves, the oracle and random returns
   and the task seed:
     app   core.run_control, one test MDP at a time (what the app runs);
     here  the authors' evaluate.evaluate, unchanged, run on this machine over the same test MDPs;
     git   the committed *_checkpoint_5000_control.npz rows (written on x86 by the reproduction).
   PASS requires app == here exactly (the app replays the authors' evaluation). app against git is reported row by
   row: on another CPU, float32 rounding can differ in the last bit and grow over the 3000 actor-critic updates, so
   a mismatch there that `here` shows too is a machine difference, which this test reports and does not hide.
   With all 100 test MDPs the 100-MDP means are compared with *_control.json and ours.json "heldout" the same way.
4. Blocks: core.block_stats on all 40 checkpoints against the cosines and scale factors in results/ours.json, and
   the authors' float32 model.cosine_similarity against its "builtin_cosine" entries (the app does not show it).
   Bit-for-bit equality is counted and the largest difference reported; PASS at |difference| <= 1e-12 for the
   double-precision values the app shows (cosine, scale); the float32 cosine is reported only.
5. Cliff walk (no committed numbers exist): core.run_cliff's points equal evaluate_cliff(updates=u) at u = 50, 100.
6. The app's handlers (app.py) run once for each view.
Exit code 0 only if every check passes.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

FAILURES = []


def check(ok, message):
    print(("" if message.startswith("REPORT") and ok else "PASS " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAILURES.append(message)


_STATE = {}


def _init():
    import torch

    torch.set_num_threads(1)
    import core

    _STATE["core"] = core
    _STATE["models"], _STATE["control"], _ = core.load_all()


def _control_job(job):
    algo, seed, i = job
    model, config = _STATE["models"][algo, seed, 5000]
    start = time.time()
    res = _STATE["core"].run_control(model, config, i)
    keep = {k: res[k] for k in ("steps", "task_seed", "transformer", "teacher", "oracle", "random")}
    keep["diverged"] = res["transformer_diverged"] or res["teacher_diverged"]
    return dict(algo=algo, seed=seed, i=i, res=keep, seconds=time.time() - start,
                step_error_median=float(np.nanmedian(res["step_error"])))


def _evaluate_job(job):
    """The authors' evaluate.evaluate, unchanged, on this machine (num_tasks test MDPs, evaluate.py defaults)."""
    algo, seed, num_tasks = job
    import contextlib
    import io

    from evaluate import evaluate

    model, config = _STATE["models"][algo, seed, 5000]
    start = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        res = evaluate(model, config, num_tasks=num_tasks)
    return dict(algo=algo, seed=seed, res=res, seconds=time.time() - start)


def _same_row(app, ref, i):
    return (bool(np.array_equal(app["steps"], ref["checkpoint_steps"])) and app["task_seed"] == int(ref["task_seeds"][i])
            and app["diverged"] is None
            and bool(np.array_equal(app["transformer"], ref["tf_returns"][i]))
            and bool(np.array_equal(app["teacher"], ref["teacher_returns"][i]))
            and app["oracle"] == ref["oracle_returns"][i] and app["random"] == ref["random_returns"][i])


def _row_diff(app, ref, i):
    return max(float(np.max(np.abs(app["transformer"] - ref["tf_returns"][i]))),
               float(np.max(np.abs(app["teacher"] - ref["teacher_returns"][i]))),
               float(abs(app["oracle"] - ref["oracle_returns"][i])), float(abs(app["random"] - ref["random_returns"][i])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="test MDPs 0, 1, 50, 99 only")
    args = parser.parse_args()
    t0 = time.time()
    import gradio
    import torch

    import core

    torch.set_num_threads(1)
    print(f"Python {platform.python_version()}, {platform.machine()}, torch {torch.__version__}, "
          f"numpy {np.__version__}, gradio {gradio.__version__}")
    print(f"Hub dataset {core.HUB_DATASET} at {core.HUB_REVISION}; author code {core.AUTHOR_COMMIT}")

    print("\n== 1. Author code")
    core.check_author_code()
    check(True, f"author_code/: {len(core.AUTHOR_SHA256)} files match their SHA-256")
    clone = PAPER / "external" / "author-code"
    if (clone / ".git").exists():
        head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        if head == core.AUTHOR_COMMIT:
            same = all((clone / n).read_bytes() == (HERE / "author_code" / n).read_bytes() for n in core.AUTHOR_SHA256)
            check(same, f"author_code/ is byte-identical to the checkout at {head[:7]}")
        else:
            print(f"skip: external/author-code is at {head[:7]}, not the pinned commit")
    else:
        print("skip: no external/author-code checkout (the SHA-256 list above is the check)")

    print("\n== 2. Inputs from the Hub")
    models, control, ours = core.load_all()
    check(len(models) == 40 and len(control) == 10, f"{len(core.HUB_SHA256)} files at {core.HUB_REVISION[:7]} "
          f"match their SHA-256 (40 checkpoints, 10 evaluation .npz + .json, ours.json)")
    in_git = PAPER / "results" / "ours.json"
    if in_git.exists():
        committed_ours = json.loads(in_git.read_text())
        check(ours == committed_ours, "ours.json on the Hub equals results/ours.json in git")
    else:  # run from the Space folder: the Hub copy (SHA-256 checked) is the committed one
        print("skip: no ../results/ours.json here; using the Hub copy, checked by SHA-256")
        committed_ours = ours

    print("\n== 3. Closed loop (K = 5000): app = core.run_control, here = authors' evaluate() on this machine, "
          "git = committed rows")
    tasks = (0, 1) if args.quick else tuple(range(core.NUM_COMMITTED_TASKS))
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        here_futures = [pool.submit(_evaluate_job, (a, s, len(tasks))) for a in ("ac", "sarsa") for s in core.SEEDS]
        app_rows = list(pool.map(_control_job, [(a, s, i) for a in ("ac", "sarsa") for s in core.SEEDS for i in tasks],
                                 chunksize=1))
        here = {(r["algo"], r["seed"]): r for r in (f.result() for f in here_futures)}
    machine_rows = []
    for algo in core.ALGORITHMS:
        for seed in core.SEEDS:
            rows = sorted((r for r in app_rows if r["algo"] == algo and r["seed"] == seed), key=lambda r: r["i"])
            ref_here, ref_git = here[algo, seed]["res"], control[algo, seed]
            app_here = sum(_same_row(r["res"], ref_here, r["i"]) for r in rows)
            app_git = [r["i"] for r in rows if not _same_row(r["res"], ref_git, r["i"])]
            here_git = [i for i in tasks if not _same_row(
                dict(steps=ref_here["checkpoint_steps"], task_seed=int(ref_here["task_seeds"][i]), diverged=None,
                     transformer=ref_here["tf_returns"][i], teacher=ref_here["teacher_returns"][i],
                     oracle=ref_here["oracle_returns"][i], random=ref_here["random_returns"][i]), ref_git, i)]
            check(app_here == len(rows),
                  f"{algo} seed {seed}: app == here on {app_here}/{len(rows)} test MDPs "
                  f"(max |diff| {max(_row_diff(r['res'], ref_here, r['i']) for r in rows):.1e}); "
                  f"{np.mean([r['seconds'] for r in rows]):.2f} s per test MDP in the app, "
                  f"{here[algo, seed]['seconds']:.0f} s for evaluate(); median one-update error "
                  f"{np.median([r['step_error_median'] for r in rows]):.1e}")
            line = (f"{algo} seed {seed}: app == git on {len(rows) - len(app_git)}/{len(rows)} test MDPs; "
                    f"here == git on {len(tasks) - len(here_git)}/{len(tasks)}")
            if app_git:
                diffs = ", ".join(f"MDP {i}: {_row_diff(rows[tasks.index(i)]['res'], ref_git, i):.1e}" for i in app_git)
                line += f"; differing rows (largest |diff| in the row): {diffs}"
                same_set = app_git == here_git
                line += (" -- the same rows differ for the authors' evaluate() here, so a machine difference"
                         if same_set else " -- NOT the same rows as here vs git")
                check(same_set, "REPORT " + line)
                machine_rows += [(algo, seed, i) for i in app_git]
            else:
                check(not here_git, line)
            if not args.quick:
                final = np.array([[r["res"]["transformer"][-1], r["res"]["teacher"][-1], r["res"]["oracle"],
                                   r["res"]["random"]] for r in rows])
                mine = dict(tf_returns=float(final[:, 0].mean()), teacher_returns=float(final[:, 1].mean()),
                            oracle_returns=float(final[:, 2].mean()), random_returns=float(final[:, 3].mean()))
                committed = ref_git["meta"]["results"]
                heldout = ours[f"{algo}/seed{seed}"]["heldout"]
                worst = max(abs(mine[k] - committed[k]) for k in mine)
                text = (f"{algo} seed {seed}: 100-MDP means (app) " + ", ".join(f"{k} {v:.6f}" for k, v in mine.items())
                        + f"; *_control.json == ours.json heldout: {committed == heldout}; app vs committed max "
                        f"|diff| {worst:.1e}")
                if worst == 0:
                    check(committed == heldout, text)
                else:
                    check(committed == heldout and app_git, "REPORT " + text + " (from the rows above)")
    print(f"rows that differ from the committed ones only because of the machine: {len(machine_rows)} of "
          f"{len(app_rows)}")

    print("\n== 4. Blocks against results/ours.json (40 checkpoints)")
    exact = {"cosine": 0, "scale": 0, "builtin_cosine": 0}
    worst = {"cosine": 0.0, "scale": 0.0, "builtin_cosine": 0.0}
    for (algo, seed, K), (model, config) in models.items():
        stats = core.block_stats(model, config)
        builtin = model.cosine_similarity(config["alpha"], config["beta"])
        entry = committed_ours[f"{algo}/seed{seed}"][str(K)]
        for name in ("P12", "V21"):
            for q, value in (("cosine", stats[name]["cosine"]), ("scale", stats[name]["scale"]),
                             ("builtin_cosine", builtin[name])):
                d = abs(value - entry[f"{q}_{name}"])
                exact[q] += d == 0
                worst[q] = max(worst[q], d)
    for q in ("cosine", "scale"):
        check(worst[q] <= 1e-12, f"{q} (double, shown in the app): {exact[q]}/80 equal bit for bit, max |diff| "
                                 f"{worst[q]:.1e} (pass at <= 1e-12)")
    print(f"REPORT builtin_cosine (authors' float32 model.cosine_similarity, not shown in the app): "
          f"{exact['builtin_cosine']}/80 equal bit for bit, max |diff| {worst['builtin_cosine']:.1e}")
    if worst["cosine"] > 0 or worst["builtin_cosine"] > 0:
        print("note: the scale factors use dot products only and are equal bit for bit; the cosines also divide by "
              "torch's norm(), whose last bits can differ between CPUs (results/ours.json was written on x86).")

    print("\n== 5. Cliff walk (no committed numbers): run_cliff against evaluate_cliff")
    from evaluate import evaluate_cliff

    for seed in core.SEEDS:
        model, config = models["sarsa", seed, 5000]
        res = core.run_cliff(model, config, seed=0)
        ok = True
        for u in (50, 100):
            ref = evaluate_cliff(model, config, updates=u, episodes=32, cap=100, seed=0)
            j = list(res["steps"]).index(u)
            for name in ("transformer", "teacher"):
                ok &= (res[name]["mean_steps"][j] == ref[name]["mean_steps"]
                       and res[name]["success_rate"][j] == ref[name]["success_rate"])
            ok &= res["random"] == ref["random"] and res["optimal_expected_steps"] == ref["optimal_expected_steps"]
        check(ok, f"sarsa seed {seed}, K = 5000, cliff seed 0: points at u = 50, 100 equal evaluate_cliff; after 100 "
                  f"updates transformer {res['transformer']['mean_steps'][-1]:.2f} steps, teacher "
                  f"{res['teacher']['mean_steps'][-1]:.2f}, optimal {res['optimal_expected_steps']:.2f}")

    print("\n== 6. App handlers")
    from concurrent.futures import ThreadPoolExecutor

    # Two actor-critic runs at once, in threads as a web server would run them: core.TORCH_RNG_LOCK must keep the
    # global torch stream of each run apart (rows 0 and 7 of seed 2 equal the committed ones on aarch64 too).
    model, config = models["ac", 2, 5000]
    with ThreadPoolExecutor(2) as threads:
        both = list(threads.map(lambda i: core.run_control(model, config, i), (0, 7)))
    ok = all(_same_row(dict(res, diverged=None), control["ac", 2], i) for res, i in zip(both, (0, 7)))
    check(ok, "two actor-critic runs in parallel threads (seed 2, test MDPs 0 and 7) equal their committed rows")
    import app

    start = time.time()
    outs = list(app.run_returns("ac", 5000, 2, "random", 7))
    check(len(outs) == 2 and "identical, largest difference 0." in outs[-1][1],
          f"run_returns(ac, K=5000, seed 2, test MDP 7) shows the transformer's curve first, then reports the "
          f"committed row as identical ({time.time() - start:.1f} s)")
    again = list(app.run_returns("ac", 5000, 2, "random", 7))
    check(len(again) == 1 and again[0] is outs[-1], "the same selection again comes from the finished runs at once")
    fig, text = list(app.run_returns("sarsa", 100, 0, "random", 3))[-1]
    check("no committed numbers" in text, "run_returns(sarsa, K=100) says there is nothing committed to compare")
    fig, text = list(app.run_returns("sarsa", 5000, 4, "cliff", 0))[-1]
    check("evaluate_cliff" in text, "run_returns(cliff walk) runs")
    blocks, conv, text = app.update_blocks("ac", 1000, 3)
    check("Committed" in text, "update_blocks(ac, K=1000, seed 3) runs")
    text = app.provenance("sarsa", 500, 1)
    check(core.HUB_REVISION in text and core.AUTHOR_COMMIT in text, "provenance names the revision and the commit")

    print(f"\n{len(FAILURES)} failed check(s); total {time.time() - t0:.0f} s with {args.workers} worker(s)")
    for message in FAILURES:
        print("FAILED:", message)
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
