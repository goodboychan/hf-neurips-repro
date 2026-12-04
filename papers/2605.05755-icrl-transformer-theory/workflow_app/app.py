"""gr.Workflow app for arXiv 2605.05755: the trained transformer next to the algorithm it implements.

The graph is workflow.json, written by build_workflow.py. Each operator of the graph is one of the Python functions
below, bound by name with gr.Workflow(bind=...). They run our trained checkpoints (Hub dataset
chans/transformer-icrl-table1-repro at a pinned revision, SHA-256 checked) with the authors' code (author_code/,
commit e9ad857) through core.py. No training happens here.

    load_checkpoint     algorithm, K, seed  -> checkpoint record (pinned file, SHA-256, config), sources text
    sample_task         checkpoint, test MDP -> the test MDP itself (transition, reward and feature arrays)
    run_transformer     checkpoint, MDP      -> the transformer's in-context run (return curve, per-update error)
    run_teacher         MDP, transformer run -> the classical SARSA / actor-critic update's run on the same MDP
    reference_policies  MDP                  -> value iteration (oracle) and a uniformly random policy
    committed_row       checkpoint, MDP      -> the same test MDP's row of the committed evaluation, if there is one
    plot_returns        the four above       -> figure, numbers and the check against the committed row
    learned_blocks      checkpoint           -> the learned effective blocks P12 and V21
    construction        checkpoint           -> the closed-form construction of the same blocks (Eq. 5 / Eq. 15)
    compare_blocks      learned, construction-> heatmaps, cosines and scale factors
    cosine_vs_budget    checkpoint           -> 1 - |cos| against K for the five seeds (the trend behind Table 1)

Values between nodes are JSON objects. The app view passes them as objects; the canvas passes an object on as its
JSON text, so every node accepts both. A torch model cannot travel as JSON, so the checkpoint node passes a record of
the pinned file and the nodes that need the weights look the model up in the copy loaded and SHA-256-checked at
start-up. Arrays travel as lists of float32 values, which JSON carries exactly; values that are not finite travel as
null, because the canvas parses node outputs with the browser's JSON parser, which rejects NaN.
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # single-threaded, as the committed runs
    os.environ.setdefault(_var, "1")

import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from collections import OrderedDict  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import gradio as gr  # noqa: E402
from gradio.utils import get_upload_folder  # noqa: E402
from gradio_client import utils as client_utils  # noqa: E402

import core  # noqa: E402

torch.set_num_threads(1)  # as evaluate.py; the committed evaluations ran single-threaded

MODELS, CONTROL, OURS = core.load_all()
BLOCK_STATS = {key: core.block_stats(*MODELS[key]) for key in MODELS}  # for the trend over K (all 40 checkpoints)

PAPER = "https://arxiv.org/abs/2605.05755"
SPACE = "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755"
README = ("https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/"
          "2605.05755-icrl-transformer-theory/README.md")
APP_SOURCE = ("https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/"
              "2605.05755-icrl-transformer-theory/workflow_app")
DATASET = f"https://huggingface.co/datasets/{core.HUB_DATASET}/tree/{core.HUB_REVISION}"
AUTHOR_TREE = f"{core.AUTHOR_REPO}/tree/{core.AUTHOR_COMMIT}"

NAMES = {"sarsa": "SARSA", "ac": "Actor-critic"}
ALGORITHM_INPUTS = {"sarsa": "sarsa", "ac": "ac", "actor-critic": "ac", "actor critic": "ac"}
# Reference palette (dataviz skill): categorical slots 1 and 2, neutral inks for the reference lines.
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#efefef", "#eb6263", "#9b1c1d"])


# ------------------------------------------------------------------------------------------------ value handling

def _obj(value, what, source):
    """A node input that is a JSON object: the object (app view) or its JSON text (canvas)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = None
    if not isinstance(value, dict) or value.get("kind") != what:
        raise gr.Error(f"This input needs the output of the '{source}' node.")
    return value


def _json(obj):
    """A JSON-safe copy of a node output: plain lists and numbers, non-finite floats as null. A record must not have
    a top-level "url" or "path" key: the canvas would take it for a file and pass on only the file reference."""
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (np.floating, float)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, (np.integer,)):
            return int(x)
        return x
    out = json.loads(json.dumps(clean(obj), allow_nan=False))
    assert not ({"url", "path"} & set(out)), "a JSON record with a url or path key reads as a file on the canvas"
    return out


def _array(values):
    """A list from a node output back to a float array (null -> nan)."""
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def _int_choice(value, allowed, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = None
    if number is None or number != int(number) or int(number) not in allowed:
        values = (f"an integer from {allowed.start} to {allowed.stop - 1}" if isinstance(allowed, range) else
                  "one of " + ", ".join(map(str, allowed)))
        raise gr.Error(f"{name} must be {values} (got {value!r}).")
    return int(number)


def _png(fig, stem):
    """Save a figure in Gradio's upload folder and return it as a file value (shown by image ports)."""
    folder = get_upload_folder()
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{stem}_{uuid.uuid4().hex[:12]}.png")
    # A blank band on top: the app view's image label sits over the top-left corner of the picture.
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.42 / fig.get_figheight()))
    fig.savefig(path, dpi=110, facecolor="white")
    return {"path": path, "url": f"/gradio_api/file={client_utils.encode_file_path(path)}", "is_file": True,
            "mime_type": "image/png", "orig_name": f"{stem}.png"}


CACHE_SIZE = 48
_CACHE_LOCK = threading.Lock()


def cached(fn):
    """Remember a node's last CACHE_SIZE results, keyed by its inputs (objects and their JSON text alike), so a
    selection that already ran on this server comes back at once. The nodes are deterministic."""
    store = OrderedDict()

    def canonical(value):
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    @functools.wraps(fn)
    def wrapper(*args):
        key = hashlib.sha256(json.dumps([canonical(a) for a in args], sort_keys=True).encode()).hexdigest()
        with _CACHE_LOCK:
            if key in store:
                store.move_to_end(key)
                return store[key]
        result = fn(*args)
        with _CACHE_LOCK:
            store[key] = result
            while len(store) > CACHE_SIZE:
                store.popitem(last=False)
        return result

    wrapper.cache = store
    return wrapper


def _model(checkpoint):
    """The model and config of a checkpoint record, after checking the record names a pinned file."""
    key = (checkpoint["algorithm"], checkpoint["seed"], checkpoint["K"])
    rel = core.checkpoint_file(*key) if key in MODELS else None
    if rel is None or checkpoint.get("file") != rel or checkpoint.get("sha256") != core.HUB_SHA256[rel]:
        raise gr.Error("The checkpoint record does not name one of the pinned checkpoint files.")
    return MODELS[key]


def _same_mdp(*records):
    ids = {(r["algorithm"], r["seed"], r["task_index"], r["task_seed"]) for r in records}
    if len(ids) != 1:
        raise gr.Error("These inputs come from different test MDPs or checkpoints; connect them to the same "
                       "'Sample test MDP' node.")


# ------------------------------------------------------------------------------------------------ the nodes: inputs

@cached
def load_checkpoint(algorithm: str, budget: str, seed: str):
    """Algorithm, training budget K and training seed -> the pinned checkpoint and where its numbers come from."""
    algo = ALGORITHM_INPUTS.get(str(algorithm or "").strip().lower())
    if algo is None:
        raise gr.Error(f"Algorithm must be SARSA or actor-critic (got {algorithm!r}).")
    K = _int_choice(budget, core.BUDGETS, "Training budget K")
    s = _int_choice(seed, core.SEEDS, "Training seed")
    rel = core.checkpoint_file(algo, s, K)
    _, config = MODELS[algo, s, K]
    record = dict(kind="checkpoint", algorithm=algo, seed=s, K=K, file=rel, sha256=core.HUB_SHA256[rel],
                  dataset=core.HUB_DATASET, revision=core.HUB_REVISION, hub_link=core.hub_url(rel),
                  config={k: config[k] for k in ("algorithm", "d", "m", "nS", "nA", "gamma", "epsilon", "window",
                                                  "alpha", "beta", "tasks", "seed")})
    return _json(record), sources_text(algo, s, K)


@cached
def sample_task(checkpoint, test_mdp: float):
    """Test MDP number i of the authors' evaluate(): its seed comes from default_rng(0), its features from the
    training seed + i. Passed on as arrays, so all branches below run on this same MDP."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    _, config = _model(ck)
    i = _int_choice(test_mdp, range(1000), "Test MDP")
    task, seed = core.sample_task(config, i)
    return _json(dict(kind="mdp", algorithm=ck["algorithm"], seed=ck["seed"], K=ck["K"], task_index=i, task_seed=seed,
                      updates=core.UPDATES[ck["algorithm"]], arrays=core.task_arrays(task)))


def _run_record(learner, mdp, res, seconds):
    return _json(dict(kind="run", learner=learner, algorithm=mdp["algorithm"], seed=mdp["seed"], K=mdp["K"],
                      task_index=mdp["task_index"], task_seed=mdp["task_seed"], steps=res["steps"],
                      returns=res["returns"], step_error=res["step_error"], theta0=res["theta0"].tolist(),
                      theta=res["theta"].tolist(), diverged=res["diverged"], seconds=round(seconds, 2)))


# --------------------------------------------------------------------------------------- the nodes: three branches

@cached
def run_transformer(checkpoint, mdp):
    """The trained transformer runs in context on the MDP: each update is the model's prediction from the last
    window of 20 transitions; the return is estimated every 10 updates."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    model, config = _model(ck)
    if (ck["algorithm"], ck["seed"]) != (mdp["algorithm"], mdp["seed"]):
        raise gr.Error("The test MDP was sampled for another checkpoint (algorithm or training seed differ).")
    start = time.time()
    res = core.transformer_run(model, config, core.task_from_arrays(mdp["arrays"]), mdp["task_index"], mdp["task_seed"])
    return _run_record("transformer", dict(mdp, K=ck["K"]), res, time.time() - start)


@cached
def run_teacher(mdp, transformer):
    """The classical update (model.teacher_update: SARSA or actor-critic) runs on the same MDP with the same random
    streams. Actor-critic, as in the authors' evaluation: its first window is collected with the policy the
    transformer's run ended with, which is why this node waits for the transformer's run."""
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    tf = _obj(transformer, "run", "Transformer in context")
    _same_mdp(mdp, tf)
    _, config = MODELS[mdp["algorithm"], mdp["seed"], mdp["K"]]  # the run's config; the weights are not used
    start = time.time()
    res = core.teacher_run(config, core.task_from_arrays(mdp["arrays"]), mdp["task_index"], mdp["task_seed"],
                           tf["theta"])
    return _run_record("teacher", dict(mdp, K=tf["K"]), res, time.time() - start)


@cached
def reference_policies(mdp):
    """Value iteration on the true MDP (the oracle) and a uniformly random policy, scored like the two runs."""
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    refs = core.reference_returns(core.task_from_arrays(mdp["arrays"]), mdp["task_seed"])
    return _json(dict(kind="references", algorithm=mdp["algorithm"], seed=mdp["seed"], task_index=mdp["task_index"],
                      task_seed=mdp["task_seed"], **refs))


@cached
def committed_row(checkpoint, mdp):
    """Row i of the committed closed-loop evaluation of this checkpoint (K = 5000 and test MDPs 0-99 only)."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    algo, seed, i = ck["algorithm"], ck["seed"], mdp["task_index"]
    committed = CONTROL[algo, seed]
    npz = core.control_file(algo, seed, "npz")
    record = dict(kind="committed", algorithm=algo, seed=seed, K=ck["K"], task_index=i, file=npz,
                  sha256=core.HUB_SHA256[npz], hub_link=core.hub_url(npz), means=committed["meta"]["results"])
    if ck["K"] != 5000:
        record.update(available=False, reason=f"The reproduction evaluated only the K = 5000 checkpoints in closed "
                                              f"loop, so this K = {ck['K']} run has no committed numbers.")
    elif i >= core.NUM_COMMITTED_TASKS:
        record.update(available=False, reason=f"Test MDP {i} is past the 100 of the committed evaluation; it is "
                                              "drawn by the same procedure (task seeds from default_rng(0)).")
    else:
        record.update(available=True, task_seed=committed["task_seeds"][i], steps=committed["checkpoint_steps"],
                      transformer=committed["tf_returns"][i], teacher=committed["teacher_returns"][i],
                      oracle=committed["oracle_returns"][i], random=committed["random_returns"][i])
    return _json(record)


# ------------------------------------------------------------------------------------------- the nodes: returns plot

def style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=9)


def fmt(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.4f}"


@cached
def plot_returns(transformer, teacher, references, committed):
    """Return against in-context update for the transformer, the teacher, the oracle and the random policy; the
    one-update error on the transformer's own prompts; the check against the committed row."""
    tf = _obj(transformer, "run", "Transformer in context")
    te = _obj(teacher, "run", "Teacher")
    refs = _obj(references, "references", "Value iteration + random policy")
    com = _obj(committed, "committed", "Committed evaluation row")
    _same_mdp(tf, te, refs)
    if (com["algorithm"], com["seed"], com["K"], com["task_index"]) != (tf["algorithm"], tf["seed"], tf["K"],
                                                                         tf["task_index"]):
        raise gr.Error("The committed row is for another checkpoint or test MDP.")
    algo, seed, K, i = tf["algorithm"], tf["seed"], tf["K"], tf["task_index"]
    steps, tf_ret, te_ret, err = (np.asarray(tf["steps"]), _array(tf["returns"]), _array(te["returns"]),
                                  _array(tf["step_error"]))

    fig = Figure(figsize=(8, 7.4), layout="constrained")
    ax, ax2 = fig.subplots(2, 1, height_ratios=(1.6, 1))
    name = "SARSA update" if algo == "sarsa" else "actor-critic update"
    # Teacher as a wide band under a thin transformer line: where the two runs coincide, blue sits inside orange.
    ax.plot(steps, te_ret, color=ORANGE, linewidth=4, alpha=0.75, label=f"Teacher: {name}")
    ax.plot(steps, tf_ret, color=BLUE, linewidth=1.4, label=f"Transformer (K = {K}, seed {seed})")
    ax.axhline(refs["oracle"], color=INK, linestyle="--", linewidth=1.2, label="Oracle (value iteration)")
    ax.axhline(refs["random"], color=INK2, linestyle=":", linewidth=1.4, label="Uniformly random policy")
    style(ax)
    ax.set_xlabel("In-context update", color=INK, fontsize=10)
    ax.set_ylabel("Discounted return", color=INK, fontsize=10)
    ax.set_title(f"{NAMES[algo]} on test MDP {i} (task seed {tf['task_seed']})", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
    ax2.semilogy(np.arange(1, len(err) + 1), err, color=BLUE, linewidth=1.2 if len(err) > 200 else 2)
    style(ax2)
    ax2.set_xlabel("In-context update", color=INK, fontsize=10)
    ax2.set_ylabel("Relative error", color=INK, fontsize=10)
    ax2.set_title("One update on the same prompt: |transformer - teacher| / |teacher step|",
                  color=INK, fontsize=10, loc="left")
    image = _png(fig, f"returns_{algo}_seed{seed}_K{K}_mdp{i}")

    lines = []
    for run in (tf, te):
        if run["diverged"]:
            lines.append(f"- **{run['learner'].capitalize()} diverged** at update {run['diverged']} "
                         "(parameter norm above 1e6); its curve stops there.")
    lines += [
        # One row per policy and short headings, so the table fits a 390 px screen without breaking numbers.
        f"| Return | At update 0 | After update {steps[-1]} | Mean of {len(steps)} points |",
        "|---|---:|---:|---:|",
        *(f"| {label} | {fmt(r[0])} | {fmt(r[-1])} | {fmt(np.nanmean(r))} |"
          for label, r in (("Transformer", tf_ret), ("Teacher", te_ret))),
        f"| Oracle | {fmt(refs['oracle'])} | {fmt(refs['oracle'])} | |",
        f"| Random | {fmt(refs['random'])} | {fmt(refs['random'])} | |",
        "",
        f"The mean is over the {len(steps)} evaluation points of the curve (every {core.EVAL_EVERY} updates).",
        "",
        f"Relative error of one in-context update (median over the {int(np.isfinite(err).sum())} updates of the "
        f"transformer's run): **{np.nanmedian(err):.1e}** (90th percentile {np.nanpercentile(err, 90):.1e}).",
        "",
    ]
    link = f"[`{com['file']}`]({com['hub_link']})"
    if com["available"]:
        diffs = [np.nanmax(np.abs(tf_ret - _array(com["transformer"]))),
                 np.nanmax(np.abs(te_ret - _array(com["teacher"]))),
                 abs(refs["oracle"] - com["oracle"]), abs(refs["random"] - com["random"])]
        same = (max(diffs) == 0 and com["task_seed"] == tf["task_seed"] and list(com["steps"]) == list(tf["steps"]))
        lines.append(f"**Check against the committed evaluation:** row {i} of {link} (all {len(steps)} points of both "
                     "curves, oracle and random): "
                     + ("identical, largest difference 0." if same else
                        f"**differs**, largest difference {max(diffs):.3e}. The committed file was written on an x86 "
                        "CPU. Long actor-critic runs depend on the last bit of float32 arithmetic, which can differ "
                        "between CPUs: on an aarch64 machine, 44 of the 500 committed actor-critic rows came out "
                        "different, and the authors' own `evaluate()` gave the same differences there "
                        "(`logs/test_app.log`)."))
    else:
        lines.append(f"**Check against the committed evaluation:** none. {com['reason']}")
    m = com["means"]
    lines += [
        "",
        f"For reference, the committed evaluation of the K = 5000 checkpoint (seed {seed}, mean over 100 test MDPs, "
        f"after the last update, {link}): transformer {m['tf_returns']:.3f}, teacher {m['teacher_returns']:.3f}, "
        f"oracle {m['oracle_returns']:.3f}, random {m['random_returns']:.3f}.",
        "",
        "Top: both runs use the same MDP and the same random streams for transitions and return estimates; where the "
        "blue line runs inside the orange band, the two runs coincide. Bottom: on each prompt of the transformer's "
        "run, the teacher's update is computed on that same prompt; the error is the distance between the two "
        "updated parameters divided by the length of the teacher's step (1 is what leaving the parameter unchanged "
        "would give; 1e-3 means the same update to about three digits).",
    ]
    if algo == "ac":
        lines.append("\nActor-critic, as in the authors' evaluation: the transformer and the teacher start from two "
                     "consecutive random draws of the initial parameter, and the teacher's first window of "
                     "transitions is collected with the policy the transformer's run ended with (the edge from the "
                     "transformer's node to the teacher's). So the curves start apart even at K = 5000. SARSA starts "
                     "both runs from zero.")
    lines.append(f"\nRun time on this server when the runs were computed: transformer {tf['seconds']:.1f} s, teacher "
                 f"{te['seconds']:.1f} s. A selection that already ran comes from the cache.")
    return image, "\n".join(lines)


# --------------------------------------------------------------------------------- the nodes: blocks vs construction

@cached
def learned_blocks(checkpoint):
    """The learned effective blocks of the checkpoint: P12 = P[:r, r:] and V21 = V[r+1:, :r], r = 2d + m + 1."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    model, config = _model(ck)
    return _json(dict(kind="blocks", source="learned", algorithm=ck["algorithm"], seed=ck["seed"], K=ck["K"],
                      **core.learned_pair(model, config)))


@cached
def construction(checkpoint):
    """The paper's closed-form construction of the same blocks (model.theoretical_matrices: Eq. 5 for SARSA,
    Eq. 15 for actor-critic, unconstrained entries set to zero). It depends on d, m, alpha and beta only."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    _, config = _model(ck)
    return _json(dict(kind="blocks", source="construction", algorithm=ck["algorithm"], seed=ck["seed"], K=ck["K"],
                      **core.construction_pair(config)))


@cached
def compare_blocks(learned, construction):
    """Signed cosine and least-squares scale of each learned block against the construction, with heatmaps."""
    ln = _obj(learned, "blocks", "Learned blocks")
    cn = _obj(construction, "blocks", "Construction")
    if ln.get("source") != "learned" or cn.get("source") != "construction":
        raise gr.Error("Connect 'Learned blocks' to the first input and 'Construction' to the second.")
    if (ln["algorithm"], ln["seed"], ln["K"]) != (cn["algorithm"], cn["seed"], cn["K"]):
        raise gr.Error("The learned blocks and the construction are for different checkpoints.")
    algo, seed, K = ln["algorithm"], ln["seed"], ln["K"]
    stats = {n: core.block_compare(ln[n], cn[n]) for n in core.BLOCKS}

    fig = Figure(figsize=(9, 6.6), layout="constrained")
    axes = fig.subplots(2, 3)
    for row, n in enumerate(core.BLOCKS):
        learned_m, target = np.asarray(ln[n], dtype=float), np.asarray(cn[n], dtype=float)
        residual = learned_m - stats[n]["scale"] * target
        lim = float(np.abs(learned_m).max()) or 1.0
        tlim = float(np.abs(target).max()) or 1.0
        for col, (matrix, limit, title) in enumerate(((learned_m, lim, f"Learned {n}"),
                                                      (target, tlim, f"Construction {n}"),
                                                      (residual, lim, "Learned - c x construction"))):
            ax = axes[row, col]
            im = ax.imshow(matrix, cmap=DIVERGING, vmin=-limit, vmax=limit, interpolation="nearest", aspect="auto")
            ax.set_title(title, fontsize=9.5, color=INK, loc="left")
            ax.tick_params(colors=INK2, labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#bbbbbb")
            fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02).ax.tick_params(labelsize=7, colors=INK2)
    fig.suptitle(f"{NAMES[algo]}, seed {seed}, K = {K}: P12 (top), V21 (bottom)", fontsize=10, color=INK)
    image = _png(fig, f"blocks_{algo}_seed{seed}_K{K}")

    committed = OURS[f"{algo}/seed{seed}"][str(K)]
    p, v = stats["P12"], stats["V21"]
    rows = [f"| {NAMES[algo]}, seed {seed}, K = {K} | P12 | V21 |", "|---|---:|---:|",
            f"| Signed cosine, computed now | {p['cosine']:.10f} | {v['cosine']:.10f} |",
            f"| Committed (`ours.json`) | {committed['cosine_P12']:.10f} | {committed['cosine_V21']:.10f} |",
            f"| 1 - \\|cos\\| | {1 - abs(p['cosine']):.2e} | {1 - abs(v['cosine']):.2e} |",
            f"| Scale c | {p['scale']:+.4f} | {v['scale']:+.4f} |"]
    diff = max(abs(stats[n][q] - committed[f"{q}_{n}"]) for n in core.BLOCKS for q in ("cosine", "scale"))
    rows += ["", "Cosines and scales computed now from the checkpoint: "
             + ("equal to the committed values bit for bit." if diff == 0 else
                f"largest difference from the committed values {diff:.1e}"
                + (". `ours.json` was written on x86; the cosine divides by torch's `norm()`, whose last bits can "
                   "differ between CPUs (the scale factors, which use dot products only, are equal)." if diff < 1e-12
                   else ".")), ""]
    rows.append(("**This checkpoint is on the negative branch (cos = -1 up to rounding).** " if p["cosine"] < 0 else "")
                + "A cosine of -1 is the same operator: the layer computes (V H)(H^T P H)/n, so negating both P and V "
                "leaves every output unchanged, and the construction is the family (c P\\*, V\\*/c) for any nonzero "
                "c. Four of our ten runs (SARSA seed 4; actor-critic seeds 0, 3, 4) landed on c < 0; on SARSA seed 4 "
                "and actor-critic seed 0 the reproduction checked that negating P and V changes the output by 0.0.")
    rows += ["", "Heatmaps: diverging colours, blue negative, gray zero, red positive; the residual (right) uses the "
             "learned block's colour scale. c is the least-squares scale "
             "of the learned block on the construction; the cosine is computed in double precision, as in the "
             "reproduction's `run_all.py`.", "",
             "The trend figure shows 1 - |cos| at all four budgets for the five training seeds. Table 1 prints 1.000 "
             "at K = 5000, that is 1 - |cos| <= 5e-4; the falsification threshold of the claim is |cos| = 0.99."]
    return image, "\n".join(rows)


@cached
def cosine_vs_budget(checkpoint):
    """1 - |cos| against the training budget K for all five seeds of the algorithm: the trend behind Table 1."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    algo, seed, K = ck["algorithm"], ck["seed"], ck["K"]
    fig = Figure(figsize=(8, 3.4), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    budgets = np.asarray(core.BUDGETS)
    for ax, n in zip(axes, core.BLOCKS):
        for other in core.SEEDS:
            if other != seed:
                gap = [1 - abs(BLOCK_STATS[algo, other, k][n]["cosine"]) for k in core.BUDGETS]
                ax.loglog(budgets, gap, color="#b5b5b5", linewidth=1, marker="o", markersize=3)
        gap = [1 - abs(BLOCK_STATS[algo, seed, k][n]["cosine"]) for k in core.BUDGETS]
        ax.loglog(budgets, gap, color=BLUE, linewidth=2, marker="o", markersize=6)
        ax.plot([K], [1 - abs(BLOCK_STATS[algo, seed, K][n]["cosine"])], marker="o", markersize=12,
                markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5)
        ax.axhline(0.01, color=INK, linestyle="--", linewidth=1)
        ax.text(110, 0.0125, "|cos| = 0.99 (falsification threshold)", fontsize=7.5, color=INK)
        style(ax)
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.set_xlabel("Training budget K (tasks)", color=INK, fontsize=9.5)
        ax.set_title(f"{n}: 1 - |cos|", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("1 - |cos| (log)", color=INK, fontsize=9.5)
    fig.suptitle(f"{NAMES[algo]}: seed {seed} in blue (circle: K = {K}), other seeds in gray", fontsize=9.5,
                 color=INK)
    return _png(fig, f"cosine_vs_K_{algo}_seed{seed}_K{K}")


# --------------------------------------------------------------------------------------------------------- sources

def sources_text(algo, seed, K):
    ckpt = core.checkpoint_file(algo, seed, K)
    npz, js = core.control_file(algo, seed, "npz"), core.control_file(algo, seed, "json")
    files = ", ".join(f"`{n}`" for n in core.AUTHOR_SHA256 if n.endswith(".py"))
    return "\n".join([
        "The trained transformer of the paper next to the classical SARSA / actor-critic update it was trained to "
        "imitate: on the same test MDP with the same random streams, and block by block against the paper's "
        "closed-form construction. Switch to the *Workflow* view to see the graph and each node's result.",
        "",
        "### Where the numbers come from",
        "",
        f"- **Checkpoint:** [`{ckpt}`]({core.hub_url(ckpt)}), SHA-256 `{core.HUB_SHA256[ckpt]}`, in "
        f"[`{core.HUB_DATASET}`]({DATASET}) at revision `{core.HUB_REVISION}`. Trained from scratch by the "
        "reproduction with the authors' `train.py`; this app does no training.",
        f"- **Committed closed-loop evaluation (K = 5000, 100 test MDPs):** [`{npz}`]({core.hub_url(npz)}) and "
        f"[`{js}`]({core.hub_url(js)}), SHA-256 `{core.HUB_SHA256[npz][:16]}...` and "
        f"`{core.HUB_SHA256[js][:16]}...`.",
        f"- **Committed cosines:** [`ours.json`]({core.hub_url('ours.json')}) (the same file as `results/ours.json` "
        "in the reproduction).",
        f"- **Author code:** [{core.AUTHOR_REPO.split('github.com/')[1]} at `{core.AUTHOR_COMMIT}`]({AUTHOR_TREE}); "
        f"{files} are copied unchanged into the app (SHA-256 checked at start-up, MIT License).",
        "- **Settings:** the authors' `evaluate.py` defaults, as in the committed evaluation: SARSA 100 and "
        "actor-critic 3000 in-context updates, a window of 20 transitions per update, a return estimate every 10 "
        "updates from 32 episodes of 50 steps, test-MDP seeds from `default_rng(0)`.",
        f"- **Reproduction:** [Space page]({SPACE}) · [README]({README}) · [paper]({PAPER}) · "
        f"[app source]({APP_SOURCE}). Verdict: **verified** (Table 1 cosines >= 0.99999 at K = 5000 for five "
        "seeds).",
        "",
        "### What this app does not show",
        "",
        "- No new training and no new claim: it replays checkpoints the reproduction already trained.",
        "- Only the four budgets K = 100, 500, 1000, 5000 and the paper's random 9-state MDP family. The paper's "
        "MountainCar runs, its ReLU, softmax, two-head and raw-score ablations, and the SARSA-only cliff walk of the "
        "authors' `evaluate_cliff` are not included.",
        "- One test MDP at a time; the 100-MDP means are quoted from the committed files, not recomputed.",
        "- Closed-loop numbers exist in the committed files only for K = 5000 and test MDPs 0-99; other runs are "
        "computed here and have nothing to be checked against.",
        "- Actor-critic runs take about 20 s or more on this free CPU Space: two runs of 3000 updates, one after the "
        "other, because the teacher's run starts from the transformer's final policy.",
    ])


# ------------------------------------------------------------------------------------------------------------- app

NODES = [load_checkpoint, sample_task, run_transformer, run_teacher, reference_policies, committed_row,
         plot_returns, learned_blocks, construction, compare_blocks, cosine_vs_budget]
DEFAULT = dict(algorithm="SARSA", budget="5000", seed="2", test_mdp=0)  # the input nodes' values in workflow.json


def run_graph(algorithm, budget, seed, test_mdp):
    """The whole graph in-process, in the order of workflow.json, with each value passed as the canvas passes it
    (objects as JSON text). Used to warm the cache at start-up and by test_app.py."""
    def node(fn, *args):
        out = fn(*[json.dumps(a) if isinstance(a, dict) else a for a in args])
        return json.loads(json.dumps(list(out) if isinstance(out, tuple) else [out], allow_nan=False))

    ck, sources = node(load_checkpoint, algorithm, budget, seed)
    mdp, = node(sample_task, ck, test_mdp)
    tf, = node(run_transformer, ck, mdp)
    te, = node(run_teacher, mdp, tf)
    refs, = node(reference_policies, mdp)
    com, = node(committed_row, ck, mdp)
    returns_image, returns_text = node(plot_returns, tf, te, refs, com)
    ln, = node(learned_blocks, ck)
    cn, = node(construction, ck)
    blocks_image, blocks_text = node(compare_blocks, ln, cn)
    trend, = node(cosine_vs_budget, ck)
    return dict(checkpoint=ck, mdp=mdp, transformer=tf, teacher=te, references=refs, committed=com,
                returns_image=returns_image, returns_text=returns_text, learned=ln, construction=cn,
                blocks_image=blocks_image, blocks_text=blocks_text, trend=trend, sources=sources)


demo = gr.Workflow(graph="workflow.json", bind=NODES)
run_graph(**DEFAULT)  # warm the cache: the default selection shows at once for the first visitor

CSS = """
/* !important: on Spaces Gradio renders server-side and does not raise the specificity of this custom CSS. */
#workflow-app .workflow-app-body {max-width: 1200px !important; margin: 0 auto !important;}
/* Gradio breaks table text anywhere, which splits words and numbers on a phone; keep them whole. */
.prose td, .prose th {overflow-wrap: normal !important; word-break: normal !important;}
@media (max-width: 600px) {.prose td, .prose th {padding: 6px 8px !important;}}
/* SHA-256 values, the revision and file names are long inline code: let them wrap in running text. */
.prose p code, .prose li code {overflow-wrap: anywhere !important; word-break: break-all !important;}
"""

if __name__ == "__main__":
    demo.launch(css=CSS, footer_links=["gradio"])
