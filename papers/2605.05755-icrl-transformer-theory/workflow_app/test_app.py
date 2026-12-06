"""Correctness test of the workflow app against the committed results of the 2605.05755 reproduction.

    python test_app.py [--workers N] [--quick]

1. The author files in author_code/ are the files at the pinned commit (SHA-256, and byte comparison with the
   ../external/author-code checkout when it exists at that commit).
2. Every input is downloaded at the pinned Hub revision and matches its SHA-256 (core.load_all).
3. Closed loop, K = 5000 checkpoints (2 algorithms x 5 seeds), each committed test MDP (all 100; --quick: 0 and 1).
   Four sets of rows are compared, each point of the transformer and teacher curves, the oracle and random returns
   and the task seed:
     nodes  the workflow's bound nodes (load_checkpoint -> sample_task -> run_transformer -> run_teacher,
            reference_policies), each value passed as the canvas passes it: arguments as a JSON list, objects as
            their JSON text, outputs as JSON without NaN;
     fn     core.run_control, the single function the previous app ran (the reference for the node split);
     here   the authors' evaluate.evaluate, unchanged, run on this machine over the same test MDPs;
     git    the committed *_checkpoint_5000_control.npz rows (written on x86 by the reproduction).
   PASS requires nodes == fn exactly (also the per-update error and the initial and final parameters of both runs),
   fn == here exactly, and the committed_row node == git. nodes against git is reported row by row: on another CPU,
   float32 rounding can differ in the last bit and grow over the 3000 actor-critic updates, so a mismatch there that
   `here` shows too is a machine difference, which this test reports and does not hide. With all 100 test MDPs the
   100-MDP means are compared with *_control.json and ours.json "heldout" the same way.
3b. The constructed transformer, on the same committed test MDPs (--quick: 0 and 1): the construction ->
   perturb_construction (eps = 0) -> run_constructed nodes (canvas form), the graph's path, against a reference run of
   check_construction.constructed_model (P*, V* taken
   from model.theoretical_matrices directly) through core.transformer_run, equal exactly (every point, per-update
   error, initial and final parameters). On every prompt of that run, the constructed transformer's update is
   compared with model.teacher_update on the same prompt: PASS at max |difference| <= 1e-6 and <= 8 float32 ulp of
   the update's largest entry (check_construction.py measured at most 4.8e-7 and 6 ulp on 3.1 million prompts). Also,
   for all 40 checkpoints, the constructed transformer's P[0], V[0] equal theoretical_matrices value for value and the
   trained checkpoint's P22 and V22 are exactly zero (so P12 and V21 alone set its update, as the blocks text says),
   and the node refuses learned blocks.
3c. The perturbation eps (the visitor's input), on the same test MDPs:
   eps = 0 gives the current numbers bit for bit: the Perturb node passes the construction on value for value (40
     configs), and the run through it equals the reference run (3b) on every row and the run of the earlier wiring
     (Construction straight into run_constructed) on test MDP 0 of each checkpoint;
   the error grows with eps: on the error-against-eps node's prompts (the first 100 classical updates), the median
     one-update error of P*, V* + noise rises strictly from eps = 0 through every eps of the sweep from 1e-6 to 3.16,
     on every row, and is proportional to eps from 1e-5 to 1e-2 (median / eps varies by at most 25%); in closed loop
     (run_constructed through the nodes, test MDP 0 of each checkpoint) the median error rises strictly over
     eps = 0, 1e-4, 1e-3, 1e-2, 0.1;
   the same output on every run for a given seed: the Perturb node (cache bypassed) gives the same JSON twice for all
     40 configs and every eps choice, and the same in a worker process as in this one; error_vs_eps gives the same
     figure bytes and text (run time aside) twice; another seed gives another direction;
   the perturbed blocks' cosine with the construction is 1/sqrt(1 + eps^2) and their scale 1 (to float32 rounding),
   and the node refuses an eps that is not a number from 0 to 10.
4. Blocks, all 40 checkpoints: the learned_blocks and construction nodes (canvas form) and the comparison that the
   compare_blocks node computes, against core.block_stats (the previous app's function; bit for bit) and against the
   cosines and scale factors in results/ours.json (bit-for-bit count and largest difference; PASS at
   |difference| <= 1e-12). The compare_blocks node's table is checked to print those values. The authors' float32
   model.cosine_similarity is compared with ours.json "builtin_cosine" and reported only (the app does not show it).
5. Cliff walk (no committed numbers; not a node of the graph): core.run_cliff's points equal evaluate_cliff(updates=u)
   at u = 50, 100.
6. The app: workflow.json is what build_workflow.py writes; each operator's input ports are its bound function's
   parameters in order; two actor-critic runs through the nodes in parallel threads give their committed rows
   (core.TORCH_RNG_LOCK); the trained and the constructed transformer's nodes and the teacher's, started together as
   the canvas runs one level of the graph, give the committed rows or the same run alone (both transformer nodes
   touch torch's global stream), with at most one run inside core at a time (app._RUN_LOCK); the server-side
   executor of gr.Workflow runs the whole graph (what the app view's Run does) for a SARSA and an actor-critic
   selection, and for an eps > 0; the plot node's texts, the constructed transformer's included;
   the cache, and that a new eps for a selection that already ran runs only the constructed transformer again (and
   the cheap nodes after it); and a local server answers the app view's API endpoint through gradio_client.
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
NAMES = {"sarsa": "SARSA", "ac": "actor-critic"}  # the Algorithm input's choices


def check(ok, message):
    print(("" if message.startswith("REPORT") and ok else "PASS " if ok else "FAIL ") + message, flush=True)
    if not ok:
        FAILURES.append(message)


def canvas(fn, *args):
    """Call a bound node the way the canvas does: arguments as a JSON list with objects as their JSON text, the
    result back as JSON (allow_nan=False: the browser's JSON parser rejects NaN)."""
    payload = json.dumps([json.dumps(a) if isinstance(a, dict) else a for a in args])
    out = fn(*json.loads(payload))
    return json.loads(json.dumps(list(out) if isinstance(out, tuple) else [out], allow_nan=False))


def arr(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


_STATE = {}


def _init():
    import contextlib
    import io
    import warnings

    import torch

    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        import app
    import core

    _STATE.update(core=core, app=app, models=app.MODELS, control=app.CONTROL)


def _node_row(algo, seed, i, K=5000):
    app = _STATE["app"]
    ck, _ = canvas(app.load_checkpoint, NAMES[algo], str(K), str(seed))
    mdp, = canvas(app.sample_task, ck, i)
    tf, = canvas(app.run_transformer, ck, mdp)
    te, = canvas(app.run_teacher, mdp, tf)
    refs, = canvas(app.reference_policies, mdp)
    com, = canvas(app.committed_row, ck, mdp)
    return ck, mdp, tf, te, refs, com


TOL_ABS, TOL_ULP = 1e-6, 8.0  # one update, constructed transformer against teacher_update (see section 3b)


class _Recorder:
    """A constructed transformer that, on each prompt it predicts from, also computes model.teacher_update on that
    prompt and records the largest |prediction - teacher| and that difference in float32 ulp of the teacher's largest
    entry. raw = False in every checkpoint, so the prompt the transformer reads is the teacher's prompt
    (core._in_context passes prompt.H and prompt.teacher_H, the same tensor). The predictions are returned unchanged."""

    def __init__(self, model, config):
        from model import teacher_update

        self.model, self.config, self.teacher_update = model, config, teacher_update
        self.abs, self.ulp = [], []

    def eval(self):
        self.model.eval()
        return self

    def predict(self, H):
        out = self.model.predict(H)
        c = self.config
        target = self.teacher_update(H, c["algorithm"], c["d"], c["m"], c["alpha"], c["beta"])
        diff = float((out.double() - target.double()).abs().max())
        self.abs.append(diff)
        self.ulp.append(diff / float(np.spacing(np.float32(target.abs().max()))))
        return out


def _constructed_row(ck, mdp, eps="0"):
    """The graph's path to the constructed transformer's run: Construction -> Perturb (eps) -> run_constructed."""
    app = _STATE["app"]
    cn, = canvas(app.construction, ck)
    pb, = canvas(app.perturb_construction, cn, eps)
    cr, = canvas(app.run_constructed, pb, mdp)
    return cn, pb, cr


LOOP_EPS = ("0.0001", "0.001", "0.01", "0.1")  # closed-loop eps values of section 3c (test MDP 0), after eps = 0
PROPORTIONAL = (1e-5, 3.16e-5, 1e-4, 3.16e-4, 1e-3, 3.16e-3, 1e-2)  # median / eps should stay flat here


def _digest(obj):
    import hashlib

    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _sweep(model, config, i):
    """The error-against-eps node's numbers through core: median one-update error on its prompts for eps = 0 and
    every eps of core.SWEEP_EPS, and the trained transformer's."""
    core = _STATE["core"]
    task, task_seed = core.sample_task(config, i)
    prompts = core.teacher_prompts(config, task, i, task_seed)
    target = core.construction_pair(config)
    medians = {e: float(np.nanmedian(core.update_errors(
        core.constructed_transformer(config, core.perturbed_pair(target, e)), prompts, config)))
        for e in (0.0,) + core.SWEEP_EPS}
    return medians, float(np.nanmedian(core.update_errors(model, prompts, config)))


def _control_job(job):
    algo, seed, i = job
    core, control = _STATE["core"], _STATE["control"][algo, seed]
    model, config = _STATE["models"][algo, seed, 5000]
    start = time.time()
    fn = core.run_control(model, config, i)
    seconds_fn = time.time() - start
    start = time.time()
    ck, mdp, tf, te, refs, com = _node_row(algo, seed, i)
    seconds_nodes = time.time() - start
    start = time.time()
    cn, pb, cr = _constructed_row(ck, mdp)
    seconds_cr_nodes = time.time() - start
    # 3c: the error-against-eps numbers on every row; on test MDP 0, the earlier wiring, the closed loop over eps and
    # the Perturb node's output in this worker process.
    sweep, trained_sweep = _sweep(model, config, i)
    extra = {}
    if i == 0:
        app = _STATE["app"]
        direct, = canvas(app.run_constructed.__wrapped__, cn, mdp)  # Construction straight into the run (before 3c)
        extra["direct_eq"] = all(direct[k] == cr[k] for k in ("steps", "returns", "step_error", "theta0", "theta",
                                                               "diverged"))
        loop = {0.0: float(np.nanmedian(arr(cr["step_error"])))}
        for e in LOOP_EPS:
            _, _, run = _constructed_row(ck, mdp, e)
            loop[float(e)] = float(np.nanmedian(arr(run["step_error"])))
        extra["loop"] = loop
        extra["perturb_digest"] = {e: _digest(canvas(app.perturb_construction.__wrapped__, cn, e)[0])
                                   for e in ("0", "0.001", "0.3")}
    from check_construction import constructed_model

    recorder = _Recorder(constructed_model(config), config)
    task, task_seed = core.sample_task(config, i)
    ref = core.transformer_run(recorder, config, task, i, task_seed)
    same = lambda a, b: bool(np.array_equal(arr(a), np.asarray(b, dtype=float), equal_nan=True))  # noqa: E731
    nodes_eq_fn = (mdp["task_seed"] == fn["task_seed"] and same(tf["steps"], fn["steps"])
                   and same(tf["returns"], fn["transformer"]) and same(te["returns"], fn["teacher"])
                   and refs["oracle"] == fn["oracle"] and refs["random"] == fn["random"]
                   and same(tf["step_error"], fn["step_error"])
                   and same(tf["theta0"], fn["transformer_theta0"]) and same(tf["theta"], fn["transformer_theta"])
                   and same(te["theta0"], fn["teacher_theta0"]) and same(te["theta"], fn["teacher_theta"])
                   and tf["diverged"] == fn["transformer_diverged"] and te["diverged"] == fn["teacher_diverged"])
    committed_node_ok = (com["available"] and com["task_seed"] == int(control["task_seeds"][i])
                         and same(com["transformer"], control["tf_returns"][i])
                         and same(com["teacher"], control["teacher_returns"][i])
                         and com["oracle"] == control["oracle_returns"][i]
                         and com["random"] == control["random_returns"][i])
    keep = lambda r: {k: r[k] for k in ("steps", "task_seed", "transformer", "teacher", "oracle", "random")}  # noqa: E731
    fn_row = dict(keep(fn), diverged=fn["transformer_diverged"] or fn["teacher_diverged"])
    node_row = dict(steps=np.asarray(tf["steps"]), task_seed=mdp["task_seed"], transformer=arr(tf["returns"]),
                    teacher=arr(te["returns"]), oracle=refs["oracle"], random=refs["random"],
                    diverged=tf["diverged"] or te["diverged"])
    cons_eq = (same(cr["steps"], ref["steps"]) and same(cr["returns"], ref["returns"])
               and same(cr["step_error"], ref["step_error"]) and same(cr["theta0"], ref["theta0"])
               and same(cr["theta"], ref["theta"]) and cr["diverged"] == ref["diverged"]
               and same(cr["theta0"], tf["theta0"]))  # the trained transformer's start
    return dict(algo=algo, seed=seed, i=i, fn=fn_row, nodes=node_row, nodes_eq_fn=nodes_eq_fn,
                committed_node_ok=committed_node_ok, seconds_fn=seconds_fn, seconds_nodes=seconds_nodes,
                seconds_tf=tf["seconds"], seconds_te=te["seconds"],
                step_error_median=float(np.nanmedian(fn["step_error"])),
                cons_eq=cons_eq, cons_prompts=len(recorder.abs), cons_abs=max(recorder.abs),
                cons_ulp=max(recorder.ulp), cons_step_error_median=float(np.nanmedian(ref["step_error"])),
                cons_step_error_max=float(np.nanmax(ref["step_error"])), seconds_cr=cr["seconds"],
                seconds_cr_nodes=seconds_cr_nodes, eps0_blocks=all(pb[n] == cn[n] for n in core.BLOCKS),
                sweep=sweep, trained_sweep=trained_sweep, **extra)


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
    parser.add_argument("--quick", action="store_true", help="test MDPs 0 and 1 only")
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

    print("\n== 3. Closed loop (K = 5000): nodes = the workflow's bound nodes (canvas form), fn = core.run_control, "
          "here = authors' evaluate() on this machine, git = committed rows")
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
            nodes_fn = sum(r["nodes_eq_fn"] for r in rows)
            check(nodes_fn == len(rows),
                  f"{algo} seed {seed}: nodes == fn on {nodes_fn}/{len(rows)} test MDPs (every point of both curves, "
                  f"oracle, random, per-update error, initial and final parameters); "
                  f"{np.mean([r['seconds_nodes'] for r in rows]):.2f} s per test MDP through the nodes, "
                  f"{np.mean([r['seconds_fn'] for r in rows]):.2f} s in core.run_control")
            fn_here = sum(_same_row(r["fn"], ref_here, r["i"]) for r in rows)
            check(fn_here == len(rows),
                  f"{algo} seed {seed}: fn == here on {fn_here}/{len(rows)} test MDPs "
                  f"(max |diff| {max(_row_diff(r['fn'], ref_here, r['i']) for r in rows):.1e}); "
                  f"{here[algo, seed]['seconds']:.0f} s for evaluate(); median one-update error "
                  f"{np.median([r['step_error_median'] for r in rows]):.1e}")
            com_ok = sum(r["committed_node_ok"] for r in rows)
            check(com_ok == len(rows), f"{algo} seed {seed}: the committed_row node returns the committed row on "
                                       f"{com_ok}/{len(rows)} test MDPs")
            app_git = [r["i"] for r in rows if not _same_row(r["nodes"], ref_git, r["i"])]
            here_git = [i for i in tasks if not _same_row(
                dict(steps=ref_here["checkpoint_steps"], task_seed=int(ref_here["task_seeds"][i]), diverged=None,
                     transformer=ref_here["tf_returns"][i], teacher=ref_here["teacher_returns"][i],
                     oracle=ref_here["oracle_returns"][i], random=ref_here["random_returns"][i]), ref_git, i)]
            line = (f"{algo} seed {seed}: nodes == git on {len(rows) - len(app_git)}/{len(rows)} test MDPs; "
                    f"here == git on {len(tasks) - len(here_git)}/{len(tasks)}")
            if app_git:
                diffs = ", ".join(f"MDP {i}: {_row_diff(rows[tasks.index(i)]['nodes'], ref_git, i):.1e}"
                                  for i in app_git)
                line += f"; differing rows (largest |diff| in the row): {diffs}"
                same_set = app_git == here_git
                line += (" -- the same rows differ for the authors' evaluate() here, so a machine difference"
                         if same_set else " -- NOT the same rows as here vs git")
                check(same_set, "REPORT " + line)
                machine_rows += [(algo, seed, i) for i in app_git]
            else:
                check(not here_git, line)
            if not args.quick:
                final = np.array([[r["nodes"]["transformer"][-1], r["nodes"]["teacher"][-1], r["nodes"]["oracle"],
                                   r["nodes"]["random"]] for r in rows])
                mine = dict(tf_returns=float(final[:, 0].mean()), teacher_returns=float(final[:, 1].mean()),
                            oracle_returns=float(final[:, 2].mean()), random_returns=float(final[:, 3].mean()))
                committed = ref_git["meta"]["results"]
                heldout = ours[f"{algo}/seed{seed}"]["heldout"]
                worst = max(abs(mine[k] - committed[k]) for k in mine)
                text = (f"{algo} seed {seed}: 100-MDP means (nodes) "
                        + ", ".join(f"{k} {v:.6f}" for k, v in mine.items())
                        + f"; *_control.json == ours.json heldout: {committed == heldout}; nodes vs committed max "
                        f"|diff| {worst:.1e}")
                if worst == 0:
                    check(committed == heldout, text)
                else:
                    check(committed == heldout and app_git, "REPORT " + text + " (from the rows above)")
    print(f"rows that differ from the committed ones only because of the machine: {len(machine_rows)} of "
          f"{len(app_rows)}")
    for algo in core.ALGORITHMS:
        rows = [r for r in app_rows if r["algo"] == algo]
        print(f"REPORT {algo}: run time per test MDP in the nodes on this machine (one core per worker, "
              f"{args.workers} workers): transformer {np.median([r['seconds_tf'] for r in rows]):.2f} s, teacher "
              f"{np.median([r['seconds_te'] for r in rows]):.2f} s (medians)")

    print("\n== 3b. The constructed transformer (P*, V*; no training) on the same test MDPs: nodes = construction -> "
          "perturb_construction (eps = 0) -> run_constructed (canvas form), ref = check_construction.constructed_model "
          "through core.transformer_run")
    import contextlib
    import io
    import warnings

    import torch

    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        import app
    from check_construction import constructed_model
    from model import theoretical_matrices

    for algo in core.ALGORITHMS:
        for seed in core.SEEDS:
            rows = [r for r in app_rows if r["algo"] == algo and r["seed"] == seed]
            eq = sum(r["cons_eq"] for r in rows)
            check(eq == len(rows), f"{algo} seed {seed}: nodes == ref on {eq}/{len(rows)} test MDPs (every point of the "
                                   "curve, per-update error, initial and final parameters; the initial parameter is "
                                   "the trained transformer's)")
        rows = [r for r in app_rows if r["algo"] == algo]
        n = sum(r["cons_prompts"] for r in rows)
        worst_abs, worst_ulp = max(r["cons_abs"] for r in rows), max(r["cons_ulp"] for r in rows)
        check(worst_abs <= TOL_ABS and worst_ulp <= TOL_ULP and n >= 1000,
              f"{algo}: one update of the constructed transformer against model.teacher_update on the same prompt, "
              f"every prompt of its runs on {len(rows)} committed test MDPs ({n} prompts): max |difference| "
              f"{worst_abs:.2e}, max {worst_ulp:.1f} float32 ulp of the update (pass at <= {TOL_ABS:.0e} and <= "
              f"{TOL_ULP:.0f} ulp); relative to the step: median {np.median([r['cons_step_error_median'] for r in rows]):.1e}, "
              f"max {max(r['cons_step_error_max'] for r in rows):.1e}")
        print(f"REPORT {algo}: run time of the constructed transformer's node per test MDP on this machine: "
              f"{np.median([r['seconds_cr'] for r in rows]):.2f} s (median)")
    weights_ok, zero_ok = 0, 0
    for (algo, seed, K), (model, config) in models.items():
        ck, _ = canvas(app.load_checkpoint, NAMES[algo], str(K), str(seed))
        cn, = canvas(app.construction, ck)
        built = core.constructed_transformer(config, cn)
        P, V = theoretical_matrices(algo, config["d"], config["m"], config["alpha"], config["beta"])
        reference = constructed_model(config)
        weights_ok += (torch.equal(built.P[0], P) and torch.equal(built.V[0], V) and torch.equal(reference.P[0], P)
                       and torch.equal(reference.V[0], V))
        r = 2 * config["d"] + config["m"] + 1
        zero_ok += bool((model.P[0][r:, r:] == 0).all() and (model.V[0][r + 1:, r:] == 0).all())
    check(weights_ok == 40, f"the constructed transformer's P[0], V[0] (from the construction node's blocks) equal "
                            f"model.theoretical_matrices value for value for {weights_ok}/40 checkpoint configs")
    check(zero_ok == 40, f"the trained checkpoints' P22 = P[r:, r:] and V22 = V[r+1:, r:] are exactly zero in "
                         f"{zero_ok}/40 (the blocks text says P12 and V21 alone set the trained update)")
    ck, _ = canvas(app.load_checkpoint, "SARSA", "5000", "2")
    mdp, = canvas(app.sample_task, ck, 0)
    learned, = canvas(app.learned_blocks, ck)
    try:
        canvas(app.run_constructed, learned, mdp)
        check(False, "the constructed-transformer node refuses learned blocks")
    except Exception as e:  # gr.Error
        check("Construction" in str(e), f"the constructed-transformer node refuses learned blocks: {e}")

    print("\n== 3c. The perturbation eps (the visitor's input): Construction -> Perturb P*, V* by eps -> "
          "Constructed transformer, and the error-against-eps node")
    eps0 = sum(r["eps0_blocks"] for r in app_rows)
    check(eps0 == len(app_rows), f"eps = 0: the Perturb node passes the construction on value for value on "
                                 f"{eps0}/{len(app_rows)} rows, and the run through it equals the reference run on "
                                 f"{sum(r['cons_eq'] for r in app_rows)}/{len(app_rows)} (3b above)")
    firsts = [r for r in app_rows if r["i"] == 0]
    direct = sum(r["direct_eq"] for r in firsts)
    check(direct == len(firsts), f"eps = 0: the run through the Perturb node equals the run of the earlier wiring "
                                 f"(Construction straight into the run) on {direct}/{len(firsts)} checkpoints "
                                 "(test MDP 0; every point, per-update error, initial and final parameters)")
    for algo in core.ALGORITHMS:
        rows = [r for r in app_rows if r["algo"] == algo]
        rising = sum(all(r["sweep"][a] < r["sweep"][b] for a, b in zip(
            (0.0,) + tuple(e for e in core.SWEEP_EPS if e >= 1e-6), tuple(e for e in core.SWEEP_EPS if e >= 1e-6)))
            for r in rows)
        whole = sum(all(a < b for a, b in zip([r["sweep"][e] for e in (0.0,) + core.SWEEP_EPS],
                                              [r["sweep"][e] for e in core.SWEEP_EPS])) for r in rows)
        ratio = [max(r["sweep"][e] / e for e in PROPORTIONAL) / min(r["sweep"][e] / e for e in PROPORTIONAL)
                 for r in rows]
        slope = [r["sweep"][1e-3] / 1e-3 for r in rows]
        check(rising == len(rows), f"{algo}: on the error-against-eps prompts, the median one-update error rises "
                                   f"strictly from eps = 0 through eps = 1e-6 ... 3.16 on {rising}/{len(rows)} rows "
                                   f"(over the whole sweep from 1e-7: {whole}/{len(rows)}); eps = 0: median "
                                   f"{np.median([r['sweep'][0.0] for r in rows]):.1e} (largest "
                                   f"{max(r['sweep'][0.0] for r in rows):.1e})")
        check(max(ratio) <= 1.25, f"{algo}: proportional to eps from 1e-5 to 1e-2: median error / eps varies by at "
                                  f"most a factor {max(ratio):.3f} within a row (pass at <= 1.25); median error / eps "
                                  f"at eps = 1e-3 from {min(slope):.2f} to {max(slope):.2f} over the {len(rows)} rows")
        loops = [r for r in firsts if r["algo"] == algo]
        loop_ok = sum(all(a < b for a, b in zip(
            [r["loop"][e] for e in (0.0,) + tuple(map(float, LOOP_EPS))], [r["loop"][float(e)] for e in LOOP_EPS]))
            for r in loops)
        check(loop_ok == len(loops), f"{algo}: closed loop through the nodes (test MDP 0, {len(loops)} checkpoints): "
                                     f"the median error of the constructed run rises strictly over eps = 0, "
                                     f"{', '.join(LOOP_EPS)} on {loop_ok}/{len(loops)}; medians (seed 0): "
                                     + ", ".join(f"{loops[0]['loop'][e]:.1e}" for e in sorted(loops[0]['loop'])))
        trained = [r["trained_sweep"] for r in rows if r["i"] == 0]
        print(f"REPORT {algo}: on the same prompts, the trained K = 5000 transformer's median error (test MDP 0 of "
              f"each seed): {', '.join(f'{t:.1e}' for t in trained)}")
    same, ok_cos = 0, 0
    worst_cos, worst_scale = 0.0, 0.0
    for (algo, seed, K), (model, config) in models.items():
        ck, _ = canvas(app.load_checkpoint, NAMES[algo], str(K), str(seed))
        cn, = canvas(app.construction, ck)
        outs = [[canvas(app.perturb_construction.__wrapped__, cn, e)[0] for e in app.EPS_CHOICES] for _ in range(2)]
        same += outs[0] == outs[1]
        for e, pb in zip(app.EPS_CHOICES, outs[0]):
            for n in core.BLOCKS:
                c = core.block_compare(pb[n], cn[n])
                worst_cos = max(worst_cos, abs(c["cosine"] - 1 / np.sqrt(1 + float(e) ** 2)))
                worst_scale = max(worst_scale, abs(c["scale"] - 1))
    check(same == 40, f"the Perturb node (cache bypassed) gives the same output twice for {same}/40 checkpoint "
                      f"configs at each of the {len(app.EPS_CHOICES)} eps choices")
    check(worst_cos <= 1e-6 and worst_scale <= 1e-6,
          f"the perturbed blocks' cosine with the construction is 1/sqrt(1 + eps^2) and their scale 1: largest "
          f"differences {worst_cos:.1e} and {worst_scale:.1e} over 40 configs x {len(app.EPS_CHOICES)} eps x 2 blocks "
          "(float32 rounding of the blocks; pass at <= 1e-6)")
    worker = sum(all(r["perturb_digest"][e] == _digest(canvas(
        app.perturb_construction.__wrapped__, canvas(app.construction, canvas(app.load_checkpoint, NAMES[r["algo"]],
                                                                               "5000", str(r["seed"]))[0])[0], e)[0])
        for e in r["perturb_digest"]) for r in firsts)
    check(worker == len(firsts), f"the Perturb node's output in a worker process equals this process's on "
                                 f"{worker}/{len(firsts)} checkpoints (eps = 0, 0.001, 0.3)")
    target = core.construction_pair(models["ac", 2, 5000][1])
    check(core.perturbed_pair(target, 0.01, seed=1) != core.perturbed_pair(target, 0.01),
          "another noise seed gives another direction")
    ck, _ = canvas(app.load_checkpoint, "actor-critic", "5000", "2")
    cn, = canvas(app.construction, ck)
    pb, = canvas(app.perturb_construction, cn, "0.01")
    mdp, = canvas(app.sample_task, ck, 3)
    figures = [canvas(app.error_vs_eps.__wrapped__, ck, cn, pb, mdp) for _ in range(2)]
    strip = lambda text: [line for line in text.splitlines() if not line.startswith("Computed in")]  # noqa: E731
    same_png = Path(figures[0][0]["path"]).read_bytes() == Path(figures[1][0]["path"]).read_bytes()
    check(same_png and strip(figures[0][1]) == strip(figures[1][1]) and "**Your ε = 0.01**" in figures[0][1],
          "error_vs_eps (cache bypassed; actor-critic seed 2, test MDP 3, eps = 0.01) gives the same figure, byte for "
          "byte, and the same text (run time aside) twice; the text has the visitor's row")
    refused = []
    for bad in ("abc", "-1", "nan", "inf", "11"):
        try:
            canvas(app.perturb_construction, cn, bad)
        except Exception as e:  # gr.Error
            refused.append("must be a number from 0 to 10" in str(e))
    check(len(refused) == 5 and all(refused), "the Perturb node refuses eps = 'abc', -1, nan, inf and 11")

    print("\n== 4. Blocks (40 checkpoints): learned_blocks, construction and compare_blocks nodes against "
          "core.block_stats and results/ours.json")
    import contextlib
    import io
    import warnings

    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        import app

    exact = {"cosine": 0, "scale": 0, "builtin_cosine": 0}
    worst = {"cosine": 0.0, "scale": 0.0, "builtin_cosine": 0.0}
    node_vs_fn, table_ok = 0, 0
    for (algo, seed, K), (model, config) in models.items():
        stats = core.block_stats(model, config)
        ck, _ = canvas(app.load_checkpoint, NAMES[algo], str(K), str(seed))
        learned, = canvas(app.learned_blocks, ck)
        target, = canvas(app.construction, ck)
        _, text = canvas(app.compare_blocks, learned, target)
        nodes = {n: core.block_compare(learned[n], target[n]) for n in core.BLOCKS}
        node_vs_fn += all(nodes[n][q] == stats[n][q] for n in core.BLOCKS for q in ("cosine", "scale"))
        table_ok += (f"| Signed cosine, computed now | {stats['P12']['cosine']:.10f} | {stats['V21']['cosine']:.10f} |"
                     in text and f"| Scale c | {stats['P12']['scale']:+.4f} | {stats['V21']['scale']:+.4f} |" in text)
        builtin = model.cosine_similarity(config["alpha"], config["beta"])
        entry = committed_ours[f"{algo}/seed{seed}"][str(K)]
        for name in core.BLOCKS:
            for q, value in (("cosine", nodes[name]["cosine"]), ("scale", nodes[name]["scale"]),
                             ("builtin_cosine", builtin[name])):
                d = abs(value - entry[f"{q}_{name}"])
                exact[q] += d == 0
                worst[q] = max(worst[q], d)
    check(node_vs_fn == 40, f"nodes == core.block_stats bit for bit (cosine and scale, both blocks) on {node_vs_fn}/40 "
                            "checkpoints")
    check(table_ok == 40, f"the compare_blocks node prints those values on {table_ok}/40 checkpoints")
    for q in ("cosine", "scale"):
        check(worst[q] <= 1e-12, f"{q} (double, shown in the app) against ours.json: {exact[q]}/80 equal bit for bit, "
                                 f"max |diff| {worst[q]:.1e} (pass at <= 1e-12)")
    print(f"REPORT builtin_cosine (authors' float32 model.cosine_similarity, not shown in the app): "
          f"{exact['builtin_cosine']}/80 equal bit for bit, max |diff| {worst['builtin_cosine']:.1e}")
    if worst["cosine"] > 0 or worst["builtin_cosine"] > 0:
        print("note: the scale factors use dot products only and are equal bit for bit; the cosines also divide by "
              "torch's norm(), whose last bits can differ between CPUs (results/ours.json was written on x86).")

    print("\n== 5. Cliff walk (no committed numbers; not in the graph): run_cliff against evaluate_cliff")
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

    print("\n== 6. The app")
    import inspect
    from concurrent.futures import ThreadPoolExecutor

    import build_workflow
    from gradio.workflow_api import WorkflowExecutor, WorkflowGraph

    graph_text = (HERE / "workflow.json").read_text()
    check(json.loads(graph_text) == build_workflow.build(), "workflow.json is what build_workflow.py writes")
    graph = WorkflowGraph.from_json(graph_text)
    bound = {fn.__name__: fn for fn in app.NODES}
    ports_ok = all([p["id"] for p in op["inputs"]] == [f"in_{name}" for name in inspect.signature(bound[op["fn"]]).parameters]
                   for op in graph.operators)
    used = sorted(op["fn"] for op in graph.operators)
    check(ports_ok and used == sorted(bound), f"each of the {len(graph.operators)} operators is a bound function and "
                                              "its input ports are that function's parameters, in order")

    # Two actor-critic runs at once, in threads as the server runs nodes for two visitors: core.TORCH_RNG_LOCK must
    # keep the global torch stream of each run apart (rows 0 and 7 of seed 2 equal the committed ones on aarch64 too).
    _init()
    with ThreadPoolExecutor(2) as threads:
        both = list(threads.map(lambda i: _node_row("ac", 2, i), (0, 7)))
    ok = all(_same_row(dict(steps=np.asarray(tf["steps"]), task_seed=mdp["task_seed"], diverged=None,
                            transformer=arr(tf["returns"]), teacher=arr(te["returns"]), oracle=refs["oracle"],
                            random=refs["random"]), control["ac", 2], i)
             for (ck, mdp, tf, te, refs, com), i in zip(both, (0, 7)))
    check(ok, "two actor-critic runs through the nodes in parallel threads (seed 2, test MDPs 0 and 7) equal their "
              "committed rows")

    # The canvas runs the nodes of one level at the same time, so the trained transformer's node and the constructed
    # transformer's node start together. Both touch torch's global random stream (the run's initial-parameter draws;
    # make_model's initial weights, which the constructed node overwrites), so both must hold core.TORCH_RNG_LOCK.
    # Without the lock in core.constructed_transformer, 3 of 16 such runs came out wrong. The app also lets one
    # closed-loop run go at a time (app._RUN_LOCK): two at once were about three times slower each on the free CPU
    # Space. Each round starts all six node calls (trained, constructed, teacher; test MDPs 0 and 7) from one barrier,
    # the cache bypassed (__wrapped__), and counts how many runs are inside core at once.
    import threading

    ck, _ = canvas(app.load_checkpoint, "actor-critic", "5000", "2")
    cn, = canvas(app.construction, ck)
    pb, = canvas(app.perturb_construction, cn, "0")  # the graph's path: Construction -> Perturb (eps = 0) -> run
    mdps = {i: canvas(app.sample_task, ck, i)[0] for i in (0, 7)}
    alone = {i: canvas(app.run_constructed.__wrapped__, pb, mdps[i])[0] for i in (0, 7)}
    trained = {i: canvas(app.run_transformer.__wrapped__, ck, mdps[i])[0] for i in (0, 7)}
    jobs = [(name, i) for i in (0, 7) for name in ("run_transformer", "run_constructed", "run_teacher")]
    inside = dict(now=0, most=0)
    count_lock = threading.Lock()

    def counted(run):
        def wrapper(*args, **kwargs):
            with count_lock:
                inside["now"] += 1
                inside["most"] = max(inside["most"], inside["now"])
            try:
                return run(*args, **kwargs)
            finally:
                with count_lock:
                    inside["now"] -= 1
        return wrapper

    plain = core.transformer_run, core.teacher_run
    core.transformer_run, core.teacher_run = map(counted, plain)
    rounds, good = 5, 0
    try:
        for _ in range(rounds):
            barrier = threading.Barrier(len(jobs))

            def together(job):
                name, i = job
                fn = getattr(app, name).__wrapped__
                args = dict(run_transformer=(ck, mdps[i]), run_constructed=(pb, mdps[i]),
                            run_teacher=(mdps[i], trained[i]))[name]
                barrier.wait()
                return canvas(fn, *args)[0]

            with ThreadPoolExecutor(len(jobs)) as threads:
                outs = list(threads.map(together, jobs))
            for (name, i), out in zip(jobs, outs):
                if name == "run_transformer":
                    good += bool(np.array_equal(arr(out["returns"]), control["ac", 2]["tf_returns"][i]))
                elif name == "run_teacher":
                    good += bool(np.array_equal(arr(out["returns"]), control["ac", 2]["teacher_returns"][i]))
                else:
                    good += bool(np.array_equal(arr(out["returns"]), arr(alone[i]["returns"]))
                                 and out["theta0"] == alone[i]["theta0"] and out["theta"] == alone[i]["theta"])
    finally:
        core.transformer_run, core.teacher_run = plain
    check(good == rounds * len(jobs), f"the trained and the constructed transformer's nodes and the teacher's started "
                                      f"together, as the canvas runs one level (actor-critic seed 2, test MDPs 0 and 7, "
                                      f"{rounds} rounds of {len(jobs)} threads, cache bypassed): {good}/"
                                      f"{rounds * len(jobs)} runs equal the committed row (trained, teacher) or the "
                                      "same run alone (constructed)")
    check(inside["most"] == 1, f"the app runs one closed-loop run at a time: at most {inside['most']} of the "
                               f"{rounds * len(jobs)} runs above were inside core.transformer_run / core.teacher_run "
                               "at once")

    # The app view's Run: gr.Workflow's own server-side executor over the whole graph, with the bound functions.
    callers = app.demo._api_endpoints.callers
    subjects = [s["id"] for s in graph.subjects]
    # Calls of the two run functions (the constructed transformer's run is a core.transformer_run too), to see which
    # runs a selection starts.
    calls = dict(transformer_run=0, teacher_run=0)

    def calling(name, run):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return run(*args, **kwargs)
        return wrapper

    core.transformer_run, core.teacher_run = calling("transformer_run", plain[0]), calling("teacher_run", plain[1])
    try:
        for inputs, expect in ((dict(algorithm="SARSA", budget="5000", seed="2", test_mdp=0, eps="0"),
                                "identical, largest difference 0."),
                               (dict(algorithm="actor-critic", budget="5000", seed="2", test_mdp=7, eps="0"),
                                "identical, largest difference 0."),
                               (dict(algorithm="SARSA", budget="100", seed="0", test_mdp=3, eps="0"),
                                "no committed numbers"),
                               (dict(algorithm="actor-critic", budget="5000", seed="2", test_mdp=7, eps="0.01"),
                                "identical, largest difference 0.")):
            before = dict(calls)
            start = time.time()
            out = dict(zip(subjects, WorkflowExecutor(graph, callers).run_many(subjects, inputs)))
            seconds = time.time() - start
            runs = {k: calls[k] - before[k] for k in calls}
            images = all(os.path.exists(out[k]) for k in ("returns_figure", "eps_figure", "blocks_figure",
                                                          "trend_figure"))
            check(images and expect in out["returns_numbers"] and "Signed cosine" in out["blocks_numbers"]
                  and "| P\\*, V\\* (ε = 0) |" in out["eps_numbers"] and core.HUB_REVISION in out["sources"],
                  f"the gr.Workflow executor runs the whole graph for {inputs}: four figures, the returns text says "
                  f"'{expect}', error-against-eps, blocks and sources texts ({seconds:.1f} s, cached nodes included; "
                  f"{runs['transformer_run']} transformer runs and {runs['teacher_run']} teacher runs computed)")
            eps = float(inputs["eps"])
            if eps == 0:
                cons_text = ("| Constructed (P\\*, V\\*) |" in out["returns_numbers"]
                             and "constructed transformer **" in out["returns_numbers"]
                             and ("identical curves, largest difference 0." in out["returns_numbers"]
                                  if inputs["algorithm"] == "SARSA"
                                  else "Actor-critic start policies" in out["returns_numbers"])
                             and "Constructed transformer" in out["blocks_numbers"]
                             and "Your ε" not in out["eps_numbers"])
                check(cons_text, f"  and for {inputs['algorithm']}: the constructed transformer's row and one-update "
                                 "error in the returns text" + (", constructed and teacher curves identical" if
                                                                inputs["algorithm"] == "SARSA" else
                                                                ", the start policies") + ", and the blocks text")
            else:
                check(f"| Constructed, ε = {eps:g} |" in out["returns_numbers"]
                      and f"with noise ε = {eps:g} on P\\* and V\\*" in out["returns_numbers"]
                      and f"**Your ε = {eps:g}**" in out["eps_numbers"]
                      and runs == dict(transformer_run=1, teacher_run=0),
                      f"  and with eps = {eps:g} after the same selection at eps = 0: the returns text and the "
                      "error-against-eps text name eps, and only the constructed transformer ran again "
                      f"({runs['transformer_run']} transformer run, {runs['teacher_run']} teacher runs)")
    finally:
        core.transformer_run, core.teacher_run = plain
    start = time.time()
    again = app.run_graph("actor-critic", "5000", "2", 7)
    check(time.time() - start < 1.0 and "identical, largest difference 0." in again["returns_text"],
          f"the same selection again comes from the cache ({time.time() - start:.3f} s)")
    try:
        canvas(app.load_checkpoint, "PPO", "5000", "2")
        check(False, "an unknown algorithm is refused")
    except Exception as e:  # gr.Error
        check("SARSA or actor-critic" in str(e), f"an unknown algorithm is refused: {e}")

    # A local server: the app view's API endpoint through gradio_client.
    from gradio_client import Client

    app.demo.launch(server_port=7899, prevent_thread_lock=True, quiet=True)
    try:
        client = Client("http://127.0.0.1:7899/", verbose=False)
        api = client.view_api(print_info=False, return_format="dict")["named_endpoints"]
        name = next(n for n in api if n.startswith("/returns"))
        result = client.predict("SARSA", "500", "4", 21, "0.001", api_name=name)
        check(len(result) == 8 and "no committed numbers" in result[1] and os.path.exists(result[0])
              and "**Your ε = 0.001**" in result[3] and os.path.exists(result[2]),
              f"a local server answers {name} (the app view's endpoint) through gradio_client: 5 inputs, 8 outputs")
    finally:
        app.demo.close()

    print(f"\n{len(FAILURES)} failed check(s); total {time.time() - t0:.0f} s with {args.workers} worker(s)")
    for message in FAILURES:
        print("FAILED:", message)
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
