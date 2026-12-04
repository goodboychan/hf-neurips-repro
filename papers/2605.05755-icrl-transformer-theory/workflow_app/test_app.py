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
4. Blocks, all 40 checkpoints: the learned_blocks and construction nodes (canvas form) and the comparison that the
   compare_blocks node computes, against core.block_stats (the previous app's function; bit for bit) and against the
   cosines and scale factors in results/ours.json (bit-for-bit count and largest difference; PASS at
   |difference| <= 1e-12). The compare_blocks node's table is checked to print those values. The authors' float32
   model.cosine_similarity is compared with ours.json "builtin_cosine" and reported only (the app does not show it).
5. Cliff walk (no committed numbers; not a node of the graph): core.run_cliff's points equal evaluate_cliff(updates=u)
   at u = 50, 100.
6. The app: workflow.json is what build_workflow.py writes; each operator's input ports are its bound function's
   parameters in order; two actor-critic runs through the nodes in parallel threads give their committed rows
   (core.TORCH_RNG_LOCK); the server-side executor of gr.Workflow runs the whole graph (what the app view's Run
   does) for a SARSA and an actor-critic selection; the plot node's texts; the cache; and a local server answers the
   app view's API endpoint through gradio_client.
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
    return dict(algo=algo, seed=seed, i=i, fn=fn_row, nodes=node_row, nodes_eq_fn=nodes_eq_fn,
                committed_node_ok=committed_node_ok, seconds_fn=seconds_fn, seconds_nodes=seconds_nodes,
                seconds_tf=tf["seconds"], seconds_te=te["seconds"],
                step_error_median=float(np.nanmedian(fn["step_error"])))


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

    # The app view's Run: gr.Workflow's own server-side executor over the whole graph, with the bound functions.
    callers = app.demo._api_endpoints.callers
    subjects = [s["id"] for s in graph.subjects]
    for inputs, expect in ((dict(algorithm="SARSA", budget="5000", seed="2", test_mdp=0), "identical, largest "
                            "difference 0."),
                           (dict(algorithm="actor-critic", budget="5000", seed="2", test_mdp=7), "identical, largest "
                            "difference 0."),
                           (dict(algorithm="SARSA", budget="100", seed="0", test_mdp=3), "no committed numbers")):
        start = time.time()
        out = dict(zip(subjects, WorkflowExecutor(graph, callers).run_many(subjects, inputs)))
        images = all(os.path.exists(out[k]) for k in ("returns_figure", "blocks_figure", "trend_figure"))
        check(images and expect in out["returns_numbers"] and "Signed cosine" in out["blocks_numbers"]
              and core.HUB_REVISION in out["sources"],
              f"the gr.Workflow executor runs the whole graph for {inputs}: three figures, the returns text says "
              f"'{expect}', blocks and sources texts ({time.time() - start:.1f} s, cached nodes included)")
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
        result = client.predict("SARSA", "500", "4", 21, api_name=name)
        check(len(result) == 6 and "no committed numbers" in result[1] and os.path.exists(result[0]),
              f"a local server answers {name} (the app view's endpoint) through gradio_client: 6 outputs")
    finally:
        app.demo.close()

    print(f"\n{len(FAILURES)} failed check(s); total {time.time() - t0:.0f} s with {args.workers} worker(s)")
    for message in FAILURES:
        print("FAILED:", message)
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
