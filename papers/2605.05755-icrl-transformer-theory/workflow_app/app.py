"""gr.Workflow app for arXiv 2605.05755: the trained transformer next to the algorithm it implements.

The graph is workflow.json, written by build_workflow.py. Each operator of the graph is one of the Python functions
below, bound by name with gr.Workflow(bind=...). They run our trained checkpoints (Hub dataset
chans/transformer-icrl-table1-repro at a pinned revision, SHA-256 checked) with the authors' code (author_code/,
commit e9ad857) through core.py. No training happens here.

    load_checkpoint     algorithm, K, seed  -> checkpoint record (pinned file, SHA-256, config), sources text
    sample_task         checkpoint, test MDP -> the test MDP itself (transition, reward and feature arrays)
    run_transformer     checkpoint, MDP      -> the transformer's in-context run (return curve, per-update error)
    perturb_construction construction, eps   -> P*, V* with noise of relative size eps (the visitor's input; eps = 0:
                                                P*, V* unchanged)
    run_constructed     perturbed P*, V*, MDP -> the same run for a transformer whose weights are those blocks
    run_teacher         MDP, transformer run -> the classical SARSA / actor-critic update's run on the same MDP
    reference_policies  MDP                  -> value iteration (oracle) and a uniformly random policy
    committed_row       checkpoint, MDP      -> the same test MDP's row of the committed evaluation, if there is one
    plot_returns        the five above       -> figure, numbers and the check against the committed row
    learned_blocks      checkpoint           -> the learned effective blocks P12 and V21
    construction        checkpoint           -> the closed-form construction of the same blocks (Eq. 5 / Eq. 15),
                                                which is also what the constructed transformer runs
    compare_blocks      learned, construction-> heatmaps, cosines and scale factors
    cosine_vs_budget    checkpoint           -> 1 - |cos| against K for the five seeds (the trend behind Table 1)
    error_vs_eps        checkpoint, construction, perturbed P*, V*, MDP
                                             -> one update against the teacher's on 100 fixed prompts, for noise of
                                                every size: the visitor's eps, the trained transformer and its blocks'
                                                distance from the construction on one axis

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
# Reference palette (dataviz skill): categorical slots 1-3 (validated together: worst adjacent CVD Delta E 12.6),
# neutral inks for the reference lines.
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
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


EPS_CHOICES = ("0", "0.0001", "0.001", "0.01", "0.1", "0.3", "1", "3")  # the canvas's radio buttons
EPS_MAX = 10.0


def _eps(value):
    """The perturbation size: any number from 0 to EPS_MAX (the canvas offers EPS_CHOICES; the app view a text box)."""
    try:
        eps = float(str(value).strip())
    except (TypeError, ValueError):
        eps = None
    if eps is None or not np.isfinite(eps) or not 0 <= eps <= EPS_MAX:
        raise gr.Error(f"Perturbation ε must be a number from 0 to {EPS_MAX:g}, for example 0, 0.001 or 0.1 "
                       f"(got {value!r}).")
    return eps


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


def _run_record(learner, mdp, res, seconds, **extra):
    return _json(dict(kind="run", learner=learner, algorithm=mdp["algorithm"], seed=mdp["seed"], K=mdp["K"],
                      task_index=mdp["task_index"], task_seed=mdp["task_seed"], steps=res["steps"],
                      returns=res["returns"], step_error=res["step_error"], theta0=res["theta0"].tolist(),
                      theta=res["theta"].tolist(), diverged=res["diverged"], seconds=round(seconds, 2), **extra))


# --------------------------------------------------------------------------------------- the nodes: three branches

# One closed-loop run at a time on this server. The canvas runs the nodes of one level in threads of one process, so the
# trained and the constructed transformer's runs start together; on the free CPU Space two actor-critic runs at once
# took 37 s each instead of about 13 s one after the other (probably because each update is mostly Python work and the
# threads take turns on the interpreter). Runs of a second visitor wait here too. The numbers do not depend on it, and
# the seconds a node reports count its run, not the wait.
_RUN_LOCK = threading.Lock()


def _timed_run(run, *args):
    with _RUN_LOCK:
        start = time.time()
        res = run(*args)
        return res, time.time() - start


@cached
def run_transformer(checkpoint, mdp):
    """The trained transformer runs in context on the MDP: each update is the model's prediction from the last
    window of 20 transitions; the return is estimated every 10 updates."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    model, config = _model(ck)
    if (ck["algorithm"], ck["seed"]) != (mdp["algorithm"], mdp["seed"]):
        raise gr.Error("The test MDP was sampled for another checkpoint (algorithm or training seed differ).")
    res, seconds = _timed_run(core.transformer_run, model, config, core.task_from_arrays(mdp["arrays"]),
                              mdp["task_index"], mdp["task_seed"])
    return _run_record("transformer", dict(mdp, K=ck["K"]), res, seconds)


@cached
def perturb_construction(construction, eps: str):
    """The paper's P* and V* with noise of relative size eps in the two effective blocks (core.perturbed_pair): a
    fixed direction (seed core.NOISE_SEED), orthogonal to the construction, so a block's cosine with P* or V* is
    1 / sqrt(1 + eps^2). eps = 0 passes the construction on value for value. The visitor's one free input."""
    cn = _obj(construction, "blocks", "Construction")
    if cn.get("source") != "construction":
        raise gr.Error("Connect the 'Construction' node: this node perturbs the paper's P* and V*, not other blocks.")
    e = _eps(eps)
    _, config = MODELS[cn["algorithm"], cn["seed"], cn["K"]]
    target = core.construction_pair(config)
    if {n: cn[n] for n in core.BLOCKS} != target:
        raise gr.Error("These blocks are not the construction for this checkpoint's d, m, alpha and beta.")
    pair = core.perturbed_pair(target, e)
    cosine = {n: core.block_compare(pair[n], target[n])["cosine"] for n in core.BLOCKS}
    distance = {n: core.residual_size(pair[n], target[n]) for n in core.BLOCKS}
    return _json(dict(kind="blocks", source="perturbed", algorithm=cn["algorithm"], seed=cn["seed"], K=cn["K"], eps=e,
                      noise_seed=core.NOISE_SEED, cosine=cosine, distance=distance, **pair))


def _construction_blocks(blocks, config):
    """The blocks a Constructed transformer may run: the construction itself, or the construction with the app's
    noise (recomputed here from eps and the seed, so the node runs nothing else). Returns eps."""
    target = core.construction_pair(config)
    if blocks.get("source") == "construction":
        expected, eps = target, 0.0
    elif blocks.get("source") == "perturbed":
        eps = _eps(blocks.get("eps"))
        expected = core.perturbed_pair(target, eps, blocks.get("noise_seed", core.NOISE_SEED))
    else:
        raise gr.Error("Connect the 'Perturb P*, V* by ε' node (or 'Construction'): this node runs the paper's P* and "
                       "V*, with the app's noise of size ε, not other blocks.")
    if {n: blocks[n] for n in core.BLOCKS} != expected:
        raise gr.Error("These blocks are not the construction (with the app's noise of size ε) for this checkpoint's "
                       "d, m, alpha and beta.")
    return eps


@cached
def run_constructed(blocks, mdp):
    """A transformer built from the paper's construction, with no training: the authors' Transformer with P[0] = P*
    and V[0] = V* (every other entry zero), plus the noise of size eps that the Perturb node added (eps = 0: none). It
    runs in context exactly as the trained transformer does (core.transformer_run): the same test MDP, the same
    initial parameter and random streams, the same return estimates, and on each prompt the teacher's update for the
    per-update error."""
    cn = _obj(blocks, "blocks", "Perturb P*, V* by ε")
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    if (cn["algorithm"], cn["seed"]) != (mdp["algorithm"], mdp["seed"]):
        raise gr.Error("The test MDP was sampled for another checkpoint (algorithm or training seed differ).")
    _, config = MODELS[cn["algorithm"], cn["seed"], cn["K"]]  # the run's config; the trained weights are not used
    eps = _construction_blocks(cn, config)
    model = core.constructed_transformer(config, cn)
    res, seconds = _timed_run(core.transformer_run, model, config, core.task_from_arrays(mdp["arrays"]),
                              mdp["task_index"], mdp["task_seed"])
    return _run_record("constructed", dict(mdp, K=cn["K"]), res, seconds, eps=eps,
                       noise_seed=cn.get("noise_seed", core.NOISE_SEED))


@cached
def run_teacher(mdp, transformer):
    """The classical update (model.teacher_update: SARSA or actor-critic) runs on the same MDP with the same random
    streams. Actor-critic, as in the authors' evaluation: its first window is collected with the policy the
    transformer's run ended with, which is why this node waits for the transformer's run."""
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    tf = _obj(transformer, "run", "Transformer in context")
    _same_mdp(mdp, tf)
    _, config = MODELS[mdp["algorithm"], mdp["seed"], mdp["K"]]  # the run's config; the weights are not used
    res, seconds = _timed_run(core.teacher_run, config, core.task_from_arrays(mdp["arrays"]), mdp["task_index"],
                              mdp["task_seed"], tf["theta"])
    return _run_record("teacher", dict(mdp, K=tf["K"]), res, seconds)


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


LEARNERS = {"transformer": "Trained transformer", "constructed": "Constructed transformer", "teacher": "Teacher"}
EPS32 = float(np.finfo(np.float32).eps)  # one float32 rounding step at 1: 2^-23


def _gap(a, b):
    """Largest |a - b| over the points where both curves are finite (nan if there are none)."""
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[both] - b[both]))) if both.any() else float("nan")


@cached
def plot_returns(transformer, constructed, teacher, references, committed):
    """Return against in-context update for the trained transformer, the constructed transformer, the teacher, the
    oracle and the random policy; the one-update error of both transformers on their own prompts; the check against
    the committed row."""
    tf = _obj(transformer, "run", "Transformer in context")
    cr = _obj(constructed, "run", "Constructed transformer")
    te = _obj(teacher, "run", "Teacher")
    refs = _obj(references, "references", "Value iteration + random policy")
    com = _obj(committed, "committed", "Committed evaluation row")
    if (tf["learner"], cr["learner"], te["learner"]) != ("transformer", "constructed", "teacher"):
        raise gr.Error("Connect 'Transformer in context', 'Constructed transformer' and 'Teacher' to the first three "
                       "inputs, in that order.")
    _same_mdp(tf, cr, te, refs)
    if (com["algorithm"], com["seed"], com["K"], com["task_index"]) != (tf["algorithm"], tf["seed"], tf["K"],
                                                                         tf["task_index"]):
        raise gr.Error("The committed row is for another checkpoint or test MDP.")
    algo, seed, K, i = tf["algorithm"], tf["seed"], tf["K"], tf["task_index"]
    eps = cr.get("eps") or 0.0  # noise of relative size eps on P* and V* (the Perturb node); 0: the construction
    steps, tf_ret, cr_ret, te_ret = (np.asarray(tf["steps"]), _array(tf["returns"]), _array(cr["returns"]),
                                     _array(te["returns"]))
    err, cerr = _array(tf["step_error"]), _array(cr["step_error"])

    fig = Figure(figsize=(8, 8.2), layout="constrained")
    ax, ax2 = fig.subplots(2, 1, height_ratios=(1.6, 1))
    name = "SARSA update" if algo == "sarsa" else "actor-critic update"
    # Teacher as a wide band, the constructed transformer as a dashed line, the trained transformer as a thin line on
    # top: where runs coincide, the lines sit inside the band.
    h_te, = ax.plot(steps, te_ret, color=ORANGE, linewidth=5, alpha=0.75, label=f"Teacher: {name}")
    h_cr, = ax.plot(steps, cr_ret, color=AQUA, linewidth=3, linestyle=(0, (3, 1.5)),
                    label=("Constructed transformer (P*, V*; no training)" if eps == 0 else
                           f"Constructed transformer (P*, V* + noise ε = {eps:g}; no training)"))
    h_tf, = ax.plot(steps, tf_ret, color=BLUE, linewidth=1.4, label=f"Trained transformer (K = {K}, seed {seed})")
    h_or = ax.axhline(refs["oracle"], color=INK, linestyle="--", linewidth=1.2, label="Oracle (value iteration)")
    h_ra = ax.axhline(refs["random"], color=INK2, linestyle=":", linewidth=1.4, label="Uniformly random policy")
    style(ax)
    ax.set_xlabel("In-context update", color=INK, fontsize=10)
    ax.set_ylabel("Discounted return", color=INK, fontsize=10)
    ax.set_title(f"{NAMES[algo]} on test MDP {i} (task seed {tf['task_seed']})", color=INK, fontsize=11, loc="left")
    ax.legend(handles=[h_tf, h_cr, h_te, h_or, h_ra], fontsize=8.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncols=2)
    # An update that equals the teacher's bit for bit has error 0, which a log scale cannot show: left out (nan).
    width = 1.0 if len(err) > 200 else 2
    x = np.arange(1, len(err) + 1)
    ax2.plot(x, err, color=BLUE, linewidth=width, label="Trained transformer")
    ax2.plot(x, np.where(cerr > 0, cerr, np.nan), color=AQUA, linewidth=width,
             label="Constructed transformer" + ("" if eps == 0 else f" (ε = {eps:g})"))
    ax2.axhline(EPS32, color=INK2, linestyle=":", linewidth=1.2, label="float32 rounding step (1.2e-7)")
    ax2.set_yscale("log")
    style(ax2)
    ax2.set_xlabel("In-context update", color=INK, fontsize=10)
    ax2.set_ylabel("Relative error", color=INK, fontsize=10)
    ax2.set_title("One update on the same prompt: |transformer - teacher| / |teacher step|",
                  color=INK, fontsize=10, loc="left")
    ax2.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=3)
    image = _png(fig, f"returns_{algo}_seed{seed}_K{K}_mdp{i}")

    lines = []
    for run in (tf, cr, te):
        if run["diverged"]:
            lines.append(f"- **{LEARNERS[run['learner']]} diverged** at update {run['diverged']} "
                         "(parameter norm above 1e6); its curve stops there.")
    zeros = int((cerr == 0).sum())
    lines += [
        # One row per policy and short headings, so the table fits a 390 px screen without breaking numbers.
        f"| Return | At update 0 | After update {steps[-1]} | Mean of {len(steps)} points |",
        "|---|---:|---:|---:|",
        *(f"| {label} | {fmt(r[0])} | {fmt(r[-1])} | {fmt(np.nanmean(r))} |"
          for label, r in (("Trained transformer", tf_ret),
                           ("Constructed (P\\*, V\\*)" if eps == 0 else f"Constructed, ε = {eps:g}", cr_ret),
                           ("Teacher", te_ret))),
        f"| Oracle | {fmt(refs['oracle'])} | {fmt(refs['oracle'])} | |",
        f"| Random | {fmt(refs['random'])} | {fmt(refs['random'])} | |",
        "",
        f"The mean is over the {len(steps)} evaluation points of the curve (every {core.EVAL_EVERY} updates).",
        "",
        f"Relative error of one in-context update, median over the updates of each run: trained transformer "
        f"**{np.nanmedian(err):.1e}** (90th percentile {np.nanpercentile(err, 90):.1e}); constructed transformer "
        + (f"**{np.nanmedian(cerr):.1e}** (largest {np.nanmax(cerr):.1e}), of the order of one float32 rounding step "
           f"(1.2e-7)." if eps == 0 else
           f"with noise ε = {eps:g} on P\\* and V\\* **{np.nanmedian(cerr):.1e}** (largest {np.nanmax(cerr):.1e}); at "
           "ε = 0 it is of the order of one float32 rounding step (1.2e-7). The *Update error against ε* figure shows "
           "how this grows with ε.")
        + (f" On {zeros} of its {int(np.isfinite(cerr).sum())} updates the constructed transformer's update equals the "
           "teacher's bit for bit (error 0, left out of the log-scale plot)." if zeros else ""),
        "",
    ]
    same_tf = np.array_equal(cr_ret, tf_ret, equal_nan=True)
    versus_tf = ("identical, largest difference 0" if same_tf else
                 f"largest difference over the curve {_gap(cr_ret, tf_ret):.3g}")
    if algo == "sarsa":
        same_te = np.array_equal(cr_ret, te_ret, equal_nan=True)
        lines.append("**Constructed transformer against the teacher** (both start from θ = 0 with the same random "
                     "streams): " + ("identical curves, largest difference 0." if same_te else
                                     f"largest difference over the curve {_gap(cr_ret, te_ret):.3g}.")
                     + f" Against the trained transformer: {versus_tf}.")
    else:
        lines.append("**Constructed transformer against the trained transformer** (the same start and the same random "
                     f"streams, so only the weights differ): {versus_tf}.")
    lines.append("")
    link = f"[`{com['file']}`]({com['hub_link']})"
    if com["available"]:
        diffs = [np.nanmax(np.abs(tf_ret - _array(com["transformer"]))),
                 np.nanmax(np.abs(te_ret - _array(com["teacher"]))),
                 abs(refs["oracle"] - com["oracle"]), abs(refs["random"] - com["random"])]
        same = (max(diffs) == 0 and com["task_seed"] == tf["task_seed"] and list(com["steps"]) == list(tf["steps"]))
        lines.append(f"**Check against the committed evaluation:** row {i} of {link} (all {len(steps)} points of the "
                     "trained transformer's and the teacher's curves, oracle and random): "
                     + ("identical, largest difference 0." if same else
                        f"**differs**, largest difference {max(diffs):.3e}. The committed file was written on an x86 "
                        "CPU. Long actor-critic runs depend on the last bit of float32 arithmetic, which can differ "
                        "between CPUs: on an aarch64 machine, 44 of the 500 committed actor-critic rows came out "
                        "different, and the authors' own `evaluate()` gave the same differences there "
                        "(`logs/test_app.log`)."))
    else:
        lines.append(f"**Check against the committed evaluation:** none. {com['reason']}")
    lines.append("The constructed transformer is not part of the committed evaluation; `test_app.py` checks its "
                 "one-update error against the teacher's update on every prompt of the committed test MDPs.")
    m = com["means"]
    lines += [
        "",
        f"For reference, the committed evaluation of the K = 5000 checkpoint (seed {seed}, mean over 100 test MDPs, "
        f"after the last update, {link}): transformer {m['tf_returns']:.3f}, teacher {m['teacher_returns']:.3f}, "
        f"oracle {m['oracle_returns']:.3f}, random {m['random_returns']:.3f}.",
        "",
        "Top: all runs use the same MDP and the same random streams for transitions and return estimates; where a "
        "line runs inside the orange band, that run coincides with the teacher's. The constructed transformer is the "
        "authors' transformer with the paper's P\\* and V\\* as weights (the Construction node's blocks, every other "
        "entry zero), run through the same code as the trained one"
        + ("." if eps == 0 else f", here with noise of relative size ε = {eps:g} added to P\\* and V\\* (the *Perturb* "
           "node: a fixed random direction, orthogonal to the construction).")
        + " Bottom: on each prompt of each transformer's run, "
        "the teacher's update is computed on that same prompt; the error is the distance between the two updated "
        "parameters divided by the length of the teacher's step (1 is what leaving the parameter unchanged would "
        "give; 1e-3 means the same update to about three digits).",
    ]
    if algo == "ac":
        lines.append("\nActor-critic start policies. *Trained transformer:* its initial parameter is a random draw "
                     "(the authors' protocol), and its first window of transitions is collected with the uniform "
                     "policy. *Constructed transformer:* the same initial parameter, the same first window and the "
                     "same random streams, so its curve differs from the trained transformer's only through the "
                     "weights: it is the actor-critic update"
                     + ("" if eps == 0 else f" (with noise of size ε = {eps:g} in P\\* and V\\*)")
                     + " run from the trained transformer's start. *Teacher,* as "
                     "in the authors' evaluation: the next random draw, and its first window is collected with the "
                     "policy the trained transformer's run ended with (the edge from the transformer's node to the "
                     "teacher's). So the teacher's curve starts apart from the other two even at K = 5000. Over 3000 "
                     "updates a float32 rounding difference can change one sampled transition: in our check on the "
                     "500 committed actor-critic test MDPs, the constructed run and a teacher run from the same start "
                     "sampled the same transitions throughout in 496 and parted after 614 to 2472 updates in 4 "
                     "(`logs/check_construction.log`). SARSA starts all three runs from zero.")
    lines.append(f"\nRun time on this server when the runs were computed: trained transformer {tf['seconds']:.1f} s, "
                 f"constructed transformer {cr['seconds']:.1f} s, teacher {te['seconds']:.1f} s (one run at a time, "
                 "one after the other). A selection that already ran comes from the cache.")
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
    Eq. 15 for actor-critic, unconstrained entries set to zero). It depends on d, m, alpha and beta only. These are
    the weights the Constructed transformer node runs."""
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
                                                      (target, tlim, f"Constructed transformer {n}"),
                                                      (residual, lim, "Learned - c x construction"))):
            ax = axes[row, col]
            im = ax.imshow(matrix, cmap=DIVERGING, vmin=-limit, vmax=limit, interpolation="nearest", aspect="auto")
            ax.set_title(title, fontsize=9.5, color=INK, loc="left")
            ax.tick_params(colors=INK2, labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#bbbbbb")
            fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02).ax.tick_params(labelsize=7, colors=INK2)
    fig.suptitle(f"{NAMES[algo]}, seed {seed}, K = {K}: P12 (top), V21 (bottom); learned (left) and the paper's "
                 "construction P*, V* (middle)", fontsize=10, color=INK)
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
    rows += ["", "The middle column is the paper's construction P\\*, V\\* (`model.theoretical_matrices`). The "
             "*Constructed transformer* node runs exactly these two blocks, with every other entry of its P and V "
             "zero, and the returns figure shows its run. In every trained checkpoint, the other entries that reach "
             "the output (P22 = P[r:, r:] and V22 = V[r+1:, r:]) are exactly zero as well, so P12 and V21 alone set "
             "the trained transformer's update.",
             "", "Heatmaps: diverging colours, blue negative, gray zero, red positive; the residual (right) uses the "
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


# ------------------------------------------------------------------------------ the nodes: update error against eps

def _eps_of_cos(cos):
    """The noise size eps at which a block's |cos| with the construction is `cos`: |cos| = 1 / sqrt(1 + eps^2)."""
    return float(np.sqrt(1 / cos ** 2 - 1))


TABLE1_COS, THRESHOLD_COS = 0.9995, 0.99  # Table 1 prints 1.000 from |cos| = 0.9995; the claim fails below 0.99


def _one_minus_cos(eps):
    """1 - 1 / sqrt(1 + eps^2), without cancellation for small eps."""
    root = np.sqrt(1 + eps * eps)
    return float(eps * eps / (root * (root + 1)))


@cached
def error_vs_eps(checkpoint, construction, perturbed, mdp):
    """One update against the teacher's on fixed prompts (the first 100 updates of the classical run on this MDP), for
    the construction with noise of every size along the same direction: where the visitor's eps sits, where the
    trained transformer sits, and how far the trained blocks are from the construction, in the same units."""
    ck = _obj(checkpoint, "checkpoint", "Load checkpoint")
    cn = _obj(construction, "blocks", "Construction")
    pb = _obj(perturbed, "blocks", "Perturb P*, V* by ε")
    mdp = _obj(mdp, "mdp", "Sample test MDP")
    if cn.get("source") != "construction" or pb.get("source") != "perturbed":
        raise gr.Error("Connect 'Construction' to the second input and 'Perturb P*, V* by ε' to the third.")
    model, config = _model(ck)
    key = (ck["algorithm"], ck["seed"], ck["K"])
    if (cn["algorithm"], cn["seed"], cn["K"]) != key or (pb["algorithm"], pb["seed"], pb["K"]) != key:
        raise gr.Error("The construction and the perturbed blocks must come from this checkpoint.")
    if (mdp["algorithm"], mdp["seed"]) != key[:2]:
        raise gr.Error("The test MDP was sampled for another checkpoint (algorithm or training seed differ).")
    target = core.construction_pair(config)
    if {n: cn[n] for n in core.BLOCKS} != target:
        raise gr.Error("These blocks are not the construction for this checkpoint's d, m, alpha and beta.")
    eps = _construction_blocks(pb, config)
    noise_seed = pb.get("noise_seed", core.NOISE_SEED)
    algo, seed, K, i = ck["algorithm"], ck["seed"], ck["K"], mdp["task_index"]

    start = time.time()
    prompts = core.teacher_prompts(config, core.task_from_arrays(mdp["arrays"]), i, mdp["task_seed"])
    errors = {e: core.update_errors(core.constructed_transformer(config, core.perturbed_pair(target, e, noise_seed)),
                                    prompts, config)
              for e in sorted(set(core.SWEEP_EPS) | {0.0, eps})}
    trained = core.update_errors(model, prompts, config)
    learned = core.learned_pair(model, config)
    distance = {n: core.residual_size(learned[n], target[n]) for n in core.BLOCKS}
    seconds = time.time() - start

    grid = np.asarray(core.SWEEP_EPS)
    med = np.array([np.nanmedian(errors[e]) for e in grid])
    lo, hi = (np.array([np.nanpercentile(errors[e], q) for e in grid]) for q in (10, 90))
    floor, mine, tr_med = np.nanmedian(errors[0.0]), np.nanmedian(errors[eps]), np.nanmedian(trained)
    # The eps at which the construction's median error equals the trained transformer's (log-log interpolation where
    # the curve rises above the rounding floor).
    rising = grid >= 1e-5
    equivalent = None
    if np.all(np.diff(med[rising]) > 0) and med[rising][0] <= tr_med <= med[rising][-1]:
        equivalent = float(np.exp(np.interp(np.log(tr_med), np.log(med[rising]), np.log(grid[rising]))))
    slope = float(med[list(grid).index(1e-3)] / 1e-3)

    fig = Figure(figsize=(8, 5.4), layout="constrained")
    ax = fig.subplots()
    ax.fill_between(grid, lo, hi, color=AQUA, alpha=0.18, linewidth=0)
    h_cur, = ax.plot(grid, med, color=AQUA, linewidth=2.2, marker="o", markersize=4,
                     label="Constructed: P*, V* + noise of size ε (median; band: 10th-90th percentile)")
    h_floor = ax.axhline(floor, color=AQUA, linestyle=":", linewidth=1.5,
                         label=f"Constructed, ε = 0: float32 rounding only (median {floor:.1e})")
    h_tr = ax.axhline(tr_med, color=BLUE, linewidth=1.6,
                      label=f"Trained transformer, K = {K}, seed {seed} (median {tr_med:.1e})")
    d_lo, d_hi = min(distance.values()), max(distance.values())
    h_dist = ax.axvspan(d_lo * 0.97, d_hi * 1.03, color=BLUE, alpha=0.16, linewidth=0,
                        label=f"Trained blocks' distance from P*, V*: P12 {distance['P12']:.1e}, V21 "
                              f"{distance['V21']:.1e}")
    # Labels low in the plot, where the curve is high: Table 1's limit to the left of its line, the threshold right.
    for cos, text, side in ((TABLE1_COS, "Table 1 prints |cos| = 1.000\nfor ε left of here", "right"),
                            (THRESHOLD_COS, "|cos| = 0.99: the claim's\nfalsification threshold", "left")):
        e = _eps_of_cos(cos)
        ax.axvline(e, color=INK2, linestyle="--", linewidth=1)
        ax.text(e * (0.85 if side == "right" else 1.18), 0.16, text, transform=ax.get_xaxis_transform(), ha=side,
                va="bottom", fontsize=7.5, color=INK2)
    if eps > 0:
        ax.plot([eps], [mine], marker="o", markersize=13, markerfacecolor="none", markeredgecolor=INK,
                markeredgewidth=1.8)
        ax.annotate(f"your ε = {eps:g}", (eps, mine), xytext=(-12, 10), textcoords="offset points", ha="right",
                    fontsize=9, color=INK)
    else:
        ax.annotate("your ε = 0: this dotted line", (grid[-1], floor), xytext=(0, 5), textcoords="offset points",
                    ha="right", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax)
    ax.set_xlabel("Noise size ε on P* and V* (relative; each block's |cos| with the construction is 1/√(1+ε²))",
                  color=INK, fontsize=9.5)
    ax.set_ylabel("One update: |transformer - teacher| / |teacher step|", color=INK, fontsize=9.5)
    ax.set_title(f"{NAMES[algo]}, test MDP {i}: one update against the teacher's, on the same {len(prompts)} prompts",
                 color=INK, fontsize=10.5, loc="left")
    ax.legend(handles=[h_cur, h_floor, h_tr, h_dist], fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncols=1)
    image = _png(fig, f"error_vs_eps_{algo}_seed{seed}_K{K}_mdp{i}_eps{eps:g}")

    def row(label, size, e):
        return f"| {label} | {size} | {np.nanmedian(e):.1e} | {np.nanpercentile(e, 90):.1e} |"

    lines = [
        f"| On the same {len(prompts)} prompts | Distance from P\\*, V\\* | Median error | 90th percentile |",
        "|---|---:|---:|---:|",
        row("P\\*, V\\* (ε = 0)", "0", errors[0.0]),
        *([row(f"**Your ε = {eps:g}**", f"{eps:g}", errors[eps])] if eps > 0 else []),
        row(f"Trained transformer (K = {K})", f"{distance['P12']:.1e}, {distance['V21']:.1e}", trained),
        "",
        "**What ε is.** The *Perturb* node adds noise to the two blocks that set the update, P12 and V21: one fixed "
        f"random direction (numpy seed {noise_seed}), with its part along P\\* (V\\*) removed, scaled to ε times the "
        "block's size. A block at distance ε from the construction has |cos| = 1/√(1+ε²) with it, so the distance is "
        "what Table 1's cosine measures: Table 1 prints 1.000 up to ε = "
        f"{_eps_of_cos(TABLE1_COS):.3f}, and the claim's falsification threshold |cos| = 0.99 is ε = "
        f"{_eps_of_cos(THRESHOLD_COS):.2f}." + ("" if eps == 0 else
                                               f" Your ε = {eps:g} is 1 − |cos| = {_one_minus_cos(eps):.1e}."),
        "",
        f"**What it does to one update.** Above the float32 rounding floor ({floor:.1e} at ε = 0), the error grows in "
        f"proportion to ε: here about {slope:.1f} × ε (median). "
        + (f"The trained transformer's median error, {tr_med:.1e}, is that of the construction with noise of size "
           f"ε ≈ {equivalent:.1e}. " if equivalent else "")
        + f"Its own blocks are at distance {distance['P12']:.1e} (P12) and {distance['V21']:.1e} (V21) from the "
        "construction, after the best scale c (the *Compare blocks* node's c and cosines; distance = "
        "√(1 − cos²)/|cos|).",
        "",
        f"**The prompts:** the first {len(prompts)} updates of the classical "
        f"{'SARSA' if algo == 'sarsa' else 'actor-critic'} update on this test MDP, from the start the trained and the "
        "constructed transformer share" + (" (all of a SARSA run)" if algo == "sarsa" else "")
        + ". Every point of the curve uses these same prompts, so the curve shows the weights alone. The returns "
        "figure shows the closed loop at your ε: the constructed transformer there runs all its updates with the "
        "perturbed weights, so small errors can add up or change the transitions it samples.",
        "",
        f"Computed in {seconds:.1f} s on this server ({len(errors)} noise sizes, {len(prompts)} prompts each, and the "
        "trained transformer).",
    ]
    return image, "\n".join(lines)


# --------------------------------------------------------------------------------------------------------- sources

def sources_text(algo, seed, K):
    ckpt = core.checkpoint_file(algo, seed, K)
    npz, js = core.control_file(algo, seed, "npz"), core.control_file(algo, seed, "json")
    files = ", ".join(f"`{n}`" for n in core.AUTHOR_SHA256 if n.endswith(".py"))
    return "\n".join([
        "The trained transformer of the paper next to the classical SARSA / actor-critic update it was trained to "
        "imitate and next to a transformer built from the paper's construction (weights P\\*, V\\*, no training): "
        "on the same test MDP with the same random streams, and block by block against that construction. The "
        "*Perturbation ε* input adds noise of relative size ε to that construction (0: none) and shows how far one "
        "update then moves from the classical update. Switch to the *Workflow* view to see the graph and each node's "
        "result.",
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
        "computed here and have nothing to be checked against. The constructed transformer is not in the committed "
        "files at all; `test_app.py` checks its one-update error over the committed test MDPs instead.",
        "- The constructed transformer runs in float32, like the trained one, so it equals the classical update to "
        "float32 rounding, not bit for bit.",
        "- The noise of the *Perturbation ε* input has one fixed direction (seed 0); other random directions are "
        "not offered.",
        "- An actor-critic selection takes about 35-46 s on this free CPU Space: three runs of 3000 updates, one at "
        "a time. A new ε for the same selection runs only the constructed transformer again.",
    ])


# ------------------------------------------------------------------------------------------------------------- app

NODES = [load_checkpoint, sample_task, run_transformer, perturb_construction, run_constructed, run_teacher,
         reference_policies, committed_row, plot_returns, learned_blocks, construction, compare_blocks,
         cosine_vs_budget, error_vs_eps]
# The input nodes' values in workflow.json.
DEFAULT = dict(algorithm="SARSA", budget="5000", seed="2", test_mdp=0, eps="0")


def run_graph(algorithm, budget, seed, test_mdp, eps="0"):
    """The whole graph in-process, in the order of workflow.json, with each value passed as the canvas passes it
    (objects as JSON text). Used to warm the cache at start-up and by test_app.py."""
    def node(fn, *args):
        out = fn(*[json.dumps(a) if isinstance(a, dict) else a for a in args])
        return json.loads(json.dumps(list(out) if isinstance(out, tuple) else [out], allow_nan=False))

    ck, sources = node(load_checkpoint, algorithm, budget, seed)
    mdp, = node(sample_task, ck, test_mdp)
    tf, = node(run_transformer, ck, mdp)
    cn, = node(construction, ck)
    pb, = node(perturb_construction, cn, eps)
    cr, = node(run_constructed, pb, mdp)
    te, = node(run_teacher, mdp, tf)
    refs, = node(reference_policies, mdp)
    com, = node(committed_row, ck, mdp)
    returns_image, returns_text = node(plot_returns, tf, cr, te, refs, com)
    ln, = node(learned_blocks, ck)
    blocks_image, blocks_text = node(compare_blocks, ln, cn)
    trend, = node(cosine_vs_budget, ck)
    eps_image, eps_text = node(error_vs_eps, ck, cn, pb, mdp)
    return dict(checkpoint=ck, mdp=mdp, transformer=tf, constructed=cr, teacher=te, references=refs, committed=com,
                returns_image=returns_image, returns_text=returns_text, learned=ln, construction=cn, perturbed=pb,
                blocks_image=blocks_image, blocks_text=blocks_text, trend=trend, eps_image=eps_image,
                eps_text=eps_text, sources=sources)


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
