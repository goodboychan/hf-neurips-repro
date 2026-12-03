"""Gradio workflow app for arXiv 2605.05755: the trained transformer next to the algorithm it implements.

Runs our trained checkpoints (Hub dataset chans/transformer-icrl-table1-repro, pinned revision, SHA-256 checked) with
the authors' code (author_code/, commit e9ad857) next to the classical SARSA / actor-critic update, and compares the
learned effective blocks with the closed-form construction. No training happens here; see core.py for the functions.
"""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # single-threaded, as the committed runs
    os.environ.setdefault(_var, "1")

from collections import OrderedDict  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

import gradio as gr

import core

torch.set_num_threads(1)  # as evaluate.py; the committed evaluations ran single-threaded

MODELS, CONTROL, OURS = core.load_all()
BLOCKS = {key: core.block_stats(*MODELS[key]) for key in MODELS}

PAPER = "https://arxiv.org/abs/2605.05755"
SPACE = "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-repro-2605.05755"
README = ("https://github.com/goodboychan/hf-neurips-repro/blob/main/papers/"
          "2605.05755-icrl-transformer-theory/README.md")
APP_SOURCE = ("https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/"
              "2605.05755-icrl-transformer-theory/workflow_app")
DATASET = f"https://huggingface.co/datasets/{core.HUB_DATASET}/tree/{core.HUB_REVISION}"
AUTHOR_TREE = f"{core.AUTHOR_REPO}/tree/{core.AUTHOR_COMMIT}"

NAMES = {"sarsa": "SARSA", "ac": "Actor-critic"}
# Reference palette (dataviz skill): categorical slots 1 and 2, neutral inks for the reference lines.
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#efefef", "#eb6263", "#9b1c1d"])


def style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=9)


def parse(algo, K, seed):
    return algo, int(seed), int(K)


# --------------------------------------------------------------------------------------------- returns side by side

def control_figure(res, algo, seed, K):
    fig = Figure(figsize=(8, 7.6), dpi=110, layout="constrained")
    fig.patch.set_facecolor("white")
    ax, ax2 = fig.subplots(2, 1, height_ratios=(1.6, 1))
    steps = res["steps"]
    teacher = "SARSA update" if algo == "sarsa" else "actor-critic update"
    # Teacher as a wide band under a thin transformer line: where the two runs coincide, blue sits inside orange.
    if "teacher" in res:  # absent while the teacher's run is still going
        ax.plot(steps, res["teacher"], color=ORANGE, linewidth=4, alpha=0.75, label=f"Teacher: {teacher}")
    ax.plot(steps, res["transformer"], color=BLUE, linewidth=1.4, label=f"Transformer (K = {K}, seed {seed})")
    ax.axhline(res["oracle"], color=INK, linestyle="--", linewidth=1.2, label="Oracle (value iteration)")
    ax.axhline(res["random"], color=INK2, linestyle=":", linewidth=1.4, label="Uniformly random policy")
    style(ax)
    ax.set_xlabel("In-context update", color=INK, fontsize=10)
    ax.set_ylabel("Discounted return", color=INK, fontsize=10)
    ax.set_title(f"{NAMES[algo]} on test MDP {res['task_index']} (task seed {res['task_seed']})",
                 color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
    err = res["step_error"]
    x = np.arange(1, len(err) + 1)
    ax2.semilogy(x, err, color=BLUE, linewidth=1.2 if len(err) > 200 else 2)
    style(ax2)
    ax2.set_xlabel("In-context update", color=INK, fontsize=10)
    ax2.set_ylabel("Relative error", color=INK, fontsize=10)
    ax2.set_title("One update on the same prompt: |transformer - teacher| / |teacher step|",
                  color=INK, fontsize=10, loc="left")
    return fig


def cliff_figure(res, seed, K, cliff_seed):
    fig = Figure(figsize=(8, 4.6), dpi=110, layout="constrained")
    fig.patch.set_facecolor("white")
    ax = fig.subplots()
    steps = res["steps"]
    ax.plot(steps, res["teacher"]["mean_steps"], color=ORANGE, linewidth=4, alpha=0.75, marker="s", markersize=10,
            label="Teacher: SARSA update")
    ax.plot(steps, res["transformer"]["mean_steps"], color=BLUE, linewidth=1.4, marker="o", markersize=5,
            label=f"Transformer (K = {K}, seed {seed})")
    ax.axhline(res["optimal_expected_steps"], color=INK, linestyle="--", linewidth=1.2,
               label="Optimal policy (expected)")
    ax.axhline(res["random"]["mean_steps"], color=INK2, linestyle=":", linewidth=1.4, label="Uniformly random policy")
    style(ax)
    ax.set_ylim(0, 105)
    ax.set_xlabel("In-context update", color=INK, fontsize=10)
    ax.set_ylabel("Mean steps to goal (cap 100)", color=INK, fontsize=10)
    ax.set_title(f"3x3 cliff walk, feature seed {cliff_seed}: lower is better", color=INK, fontsize=11, loc="left")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    return fig


def fmt(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.4f}"


def control_text(res, algo, seed, K):
    i, steps = res["task_index"], res["steps"]
    lines = []
    for key in ("transformer", "teacher"):
        if res[key + "_diverged"]:
            lines.append(f"- **{key.capitalize()} diverged** at update {res[key + '_diverged']} "
                         "(parameter norm above 1e6); its curve stops there.")
    err = res["step_error"]
    lines += [
        # One row per policy and short headings, so the table fits a 390 px screen without breaking numbers.
        f"| Return | At update 0 | After update {steps[-1]} | Mean of {len(steps)} points |",
        "|---|---:|---:|---:|",
        *(f"| {name} | {fmt(res[key][0])} | {fmt(res[key][-1])} | {fmt(np.nanmean(res[key]))} |"
          for key, name in (("transformer", "Transformer"), ("teacher", "Teacher"))),
        f"| Oracle | {fmt(res['oracle'])} | {fmt(res['oracle'])} | |",
        f"| Random | {fmt(res['random'])} | {fmt(res['random'])} | |",
        "",
        f"The mean is over the {len(steps)} evaluation points of the curve (every {core.EVAL_EVERY} updates).",
        "",
        f"Relative error of one in-context update (median over the {np.isfinite(err).sum()} updates of the "
        f"transformer's run): **{np.nanmedian(err):.1e}** (90th percentile {np.nanpercentile(err, 90):.1e}).",
        "",
    ]
    committed = CONTROL[algo, seed]
    name = core.control_file(algo, seed, "npz")
    if K == 5000 and i < core.NUM_COMMITTED_TASKS:
        diffs = [np.nanmax(np.abs(res["transformer"] - committed["tf_returns"][i])),
                 np.nanmax(np.abs(res["teacher"] - committed["teacher_returns"][i])),
                 abs(res["oracle"] - committed["oracle_returns"][i]),
                 abs(res["random"] - committed["random_returns"][i])]
        same = max(diffs) == 0 and committed["task_seeds"][i] == res["task_seed"]
        lines.append(f"**Check against the committed evaluation:** row {i} of [`{name}`]({core.hub_url(name)}) "
                     f"(all {len(steps)} points of both curves, oracle and random): "
                     + ("identical, largest difference 0." if same else
                        f"**differs**, largest difference {max(diffs):.3e}. The committed file was written on an x86 "
                        "CPU. Long actor-critic runs depend on the last bit of float32 arithmetic, which can differ "
                        "between CPUs: on an aarch64 machine, 44 of the 500 committed actor-critic rows came out "
                        "different, and the authors' own `evaluate()` gave the same differences there "
                        "(`logs/test_app.log`)."))
    elif K == 5000:
        lines.append(f"Test MDP {i} is past the 100 of the committed evaluation, so there is no committed row to "
                     "compare with; it is drawn by the same procedure (task seeds from `default_rng(0)`).")
    else:
        lines.append(f"The reproduction evaluated only the K = 5000 checkpoints in closed loop, so this K = {K} "
                     "run has no committed numbers to compare with.")
    meta = committed["meta"]["results"]
    lines.append(f"\nFor reference, the committed evaluation of the K = 5000 checkpoint (seed {seed}, mean over "
                 f"100 test MDPs, after the last update): transformer {meta['tf_returns']:.3f}, teacher "
                 f"{meta['teacher_returns']:.3f}, oracle {meta['oracle_returns']:.3f}, random "
                 f"{meta['random_returns']:.3f}.")
    lines.append("\nTop: both runs use the same MDP and the same random streams for transitions and return "
                 "estimates; where the blue line runs inside the orange band, the two runs coincide. Bottom: on "
                 "each prompt of the transformer's run, the teacher's update is computed on that same prompt; the "
                 "error is the distance between the two updated parameters divided by the length of the teacher's "
                 "step (1 is what leaving the parameter unchanged would give; 1e-3 means the same update to about three "
                 "digits).")
    if algo == "ac":
        lines.append("\nActor-critic, as in the authors' evaluation: the transformer and the teacher start from two "
                     "consecutive random draws of the initial parameter, and the teacher's first window of "
                     "transitions is collected with the policy the transformer's run ended with (the authors' code "
                     "keeps the task's last policy between the two runs). So the curves start apart even at "
                     "K = 5000. SARSA starts both runs from zero.")
    return "\n".join(lines)


def cliff_text(res):
    t, s, r = res["transformer"], res["teacher"], res["random"]
    rows = [f"| After update {res['steps'][-1]} | Mean steps to goal | Success rate (≤ 100 steps) |",
            "|---|---:|---:|",
            f"| Transformer | {t['mean_steps'][-1]:.2f} | {t['success_rate'][-1]:.2f} |",
            f"| Teacher | {s['mean_steps'][-1]:.2f} | {s['success_rate'][-1]:.2f} |",
            f"| Optimal (expected) | {res['optimal_expected_steps']:.2f} | |",
            f"| Random | {r['mean_steps']:.2f} | {r['success_rate']:.2f} |"]
    for key in ("transformer", "teacher"):
        if res[key + "_diverged"]:
            rows.append(f"\n**{key.capitalize()} diverged** at update {res[key + '_diverged']}.")
    rows.append("\nThe cliff walk is the authors' `evaluate_cliff` (32 episodes, greedy policy, 100 in-context "
                "updates of 20 steps). Its last point is `evaluate_cliff`'s result; the points in between rerun "
                "the same measurement after fewer updates. The reproduction did not evaluate the cliff walk, so "
                "there are no committed numbers for it.")
    return "\n".join(rows)


RESULTS = OrderedDict()  # finished runs of this server, newest last: a selection seen before shows at once
MAX_RESULTS = 32


def run_returns(algo, K, seed, env, task):
    """Generator: the transformer's curve as soon as its run is done, then both curves and the tables."""
    algo, seed, K = parse(algo, K, seed)
    task = int(task if task is not None else 0)
    if not 0 <= task <= 999:
        raise gr.Error("Task number must be between 0 and 999.")
    if env == "cliff" and algo != "sarsa":
        raise gr.Error("The cliff walk is SARSA only: the authors' evaluate_cliff needs a SARSA checkpoint.")
    key = (algo, seed, K, env, task)
    if key in RESULTS:
        RESULTS.move_to_end(key)
        yield RESULTS[key]
        return
    model, config = MODELS[algo, seed, K]
    if env == "cliff":
        res = core.run_cliff(model, config, seed=task)
        result = cliff_figure(res, seed, K, task), cliff_text(res)
    else:
        for phase, res in core.iter_control(model, config, task):
            if phase == "transformer":
                yield control_figure(res, algo, seed, K), (
                    f"The transformer's run is done (return {fmt(res['transformer'][-1])} after update "
                    f"{res['steps'][-1]}). **The teacher's run is next and takes about as long:** in the authors' "
                    "protocol it starts after the transformer's run, on the same task.")
        result = control_figure(res, algo, seed, K), control_text(res, algo, seed, K)
    RESULTS[key] = result
    while len(RESULTS) > MAX_RESULTS:
        RESULTS.popitem(last=False)
    yield result


# -------------------------------------------------------------------------------------- blocks against construction

def blocks_figure(algo, seed, K):
    stats = BLOCKS[algo, seed, K]
    fig = Figure(figsize=(9, 6.6), dpi=110, layout="constrained")
    fig.patch.set_facecolor("white")
    axes = fig.subplots(2, 3)
    for row, name in enumerate(("P12", "V21")):
        s = stats[name]
        learned, target = s["learned"], s["target"]
        residual = learned - s["scale"] * target
        lim = float(np.abs(learned).max()) or 1.0
        tlim = float(np.abs(target).max()) or 1.0
        panels = ((learned, lim, f"Learned {name}"),
                  (target, tlim, f"Construction {name}"),
                  (residual, lim, f"Learned - c x construction"))
        for col, (matrix, limit, title) in enumerate(panels):
            ax = axes[row, col]
            im = ax.imshow(matrix, cmap=DIVERGING, vmin=-limit, vmax=limit, interpolation="nearest", aspect="auto")
            ax.set_title(title, fontsize=9.5, color=INK, loc="left")
            ax.tick_params(colors=INK2, labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#bbbbbb")
            fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02).ax.tick_params(labelsize=7, colors=INK2)
    fig.suptitle(f"{NAMES[algo]}, seed {seed}, K = {K}: rows are P12 (top) and V21 (bottom); "
                 "the residual uses the learned block's colour scale", fontsize=10, color=INK)
    return fig


def convergence_figure(algo, seed, K):
    fig = Figure(figsize=(8, 3.4), dpi=110, layout="constrained")
    fig.patch.set_facecolor("white")
    axes = fig.subplots(1, 2, sharey=True)
    budgets = np.asarray(core.BUDGETS)
    for ax, name in zip(axes, ("P12", "V21")):
        for other in core.SEEDS:
            if other != seed:
                gap = [1 - abs(BLOCKS[algo, other, k][name]["cosine"]) for k in core.BUDGETS]
                ax.loglog(budgets, gap, color="#b5b5b5", linewidth=1, marker="o", markersize=3)
        gap = [1 - abs(BLOCKS[algo, seed, k][name]["cosine"]) for k in core.BUDGETS]
        ax.loglog(budgets, gap, color=BLUE, linewidth=2, marker="o", markersize=6)
        ax.plot([K], [1 - abs(BLOCKS[algo, seed, K][name]["cosine"])], marker="o", markersize=12,
                markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5)
        ax.axhline(0.01, color=INK, linestyle="--", linewidth=1)
        ax.text(110, 0.0125, "|cos| = 0.99 (falsification threshold)", fontsize=7.5, color=INK)
        style(ax)
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.set_xlabel("Training budget K (tasks)", color=INK, fontsize=9.5)
        ax.set_title(f"{name}: 1 - |cos|", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("1 - |cos| (log)", color=INK, fontsize=9.5)
    fig.suptitle(f"{NAMES[algo]}: seed {seed} in blue (circle: K = {K}), the other four seeds in gray",
                 fontsize=9.5, color=INK)
    return fig


def blocks_text(algo, seed, K):
    stats = BLOCKS[algo, seed, K]
    committed = OURS[f"{algo}/seed{seed}"][str(K)]
    p, v = stats["P12"], stats["V21"]
    rows = [f"| {NAMES[algo]}, seed {seed}, K = {K} | P12 | V21 |", "|---|---:|---:|",
            f"| Signed cosine, computed now | {p['cosine']:.10f} | {v['cosine']:.10f} |",
            f"| Committed (`ours.json`) | {committed['cosine_P12']:.10f} | {committed['cosine_V21']:.10f} |",
            f"| 1 - \\|cos\\| | {1 - abs(p['cosine']):.2e} | {1 - abs(v['cosine']):.2e} |",
            f"| Scale c | {p['scale']:+.4f} | {v['scale']:+.4f} |"]
    diff = max(abs(stats[n][q] - committed[f"{q}_{n}"]) for n in ("P12", "V21") for q in ("cosine", "scale"))
    rows.append("")
    rows.append("Cosines and scales computed now from the checkpoint: "
                + ("equal to the committed values bit for bit." if diff == 0 else
                   f"largest difference from the committed values {diff:.1e}."))
    negative = stats["P12"]["cosine"] < 0
    rows.append("")
    rows.append(("**This run is on the negative branch (cos = -1 up to rounding).** " if negative else "")
                + "A cosine of -1 is the same operator: the layer computes (V H)(H^T P H)/n, so negating both P and V "
                "leaves every output unchanged, and the construction is the family (c P\\*, V\\*/c) for any nonzero "
                "c. Four of our ten runs (SARSA seed 4; actor-critic seeds 0, 3, 4) landed on c < 0; on SARSA seed 4 "
                "and actor-critic seed 0 the reproduction checked that negating P and V changes the output by 0.0.")
    rows.append("")
    rows.append("Heatmaps: diverging colours, blue negative, gray zero, red positive. The construction is "
                "`model.theoretical_matrices` (unconstrained entries set to zero); c is the least-squares scale "
                "of the learned block on it.")
    return "\n".join(rows)


def update_blocks(algo, K, seed):
    algo, seed, K = parse(algo, K, seed)
    return blocks_figure(algo, seed, K), convergence_figure(algo, seed, K), blocks_text(algo, seed, K)


# --------------------------------------------------------------------------------------------------------- sources

def provenance(algo, K, seed):
    algo, seed, K = parse(algo, K, seed)
    ckpt = core.checkpoint_file(algo, seed, K)
    npz, js = core.control_file(algo, seed, "npz"), core.control_file(algo, seed, "json")
    files = ", ".join(f"`{n}`" for n in core.AUTHOR_SHA256 if n.endswith(".py"))
    return "\n".join([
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
        "- Only the four budgets K = 100, 500, 1000, 5000 and the paper's random 9-state MDP family (plus the "
        "SARSA cliff walk). The paper's MountainCar, ReLU/softmax and raw-score ablations are not included.",
        "- One test MDP at a time; the 100-MDP means are quoted from the committed files, not recomputed.",
        "- Closed-loop numbers exist in the committed files only for K = 5000; runs at K < 5000 and the cliff walk "
        "are computed here and have nothing to be checked against.",
    ])


def update_views(algo, K, seed):
    return (*update_blocks(algo, K, seed), provenance(algo, K, seed))


# ------------------------------------------------------------------------------------------------------------- UI

INTRO = f"""
# The transformer next to the algorithm it implements (arXiv 2605.05755)

[Paper]({PAPER}) · [Reproduction page]({SPACE}) · [README]({README}) · [Checkpoints]({DATASET}) ·
[Author code]({AUTHOR_TREE})

The paper trains a one-layer linear-attention transformer on SARSA and actor-critic updates and shows that its learned
blocks match a closed-form construction of those updates (Table 1). Our reproduction **verified** this: |cos| >= 0.99999
at K = 5000 training tasks for all four blocks and five seeds. This app puts each trained checkpoint next to the
classical update it was trained to imitate: on the same task and random streams (tab *Returns*), and block by block
(tab *Blocks*); tab *Sources* lists where every number comes from. Everything runs on CPU with the authors' code, unchanged.
"""

CSS = """
.gradio-container {max-width: 1100px !important; margin: 0 auto;}
#intro p, #intro a {font-size: 15px;}
/* !important: on Spaces Gradio renders server-side and does not raise the specificity of this custom CSS, so
   its own .md rules would win there. */
/* Gradio breaks table text anywhere, which splits words and numbers on a phone; keep them whole. */
.prose td, .prose th {overflow-wrap: normal !important; word-break: normal !important;}
@media (max-width: 600px) {.prose td, .prose th {padding: 6px 8px !important;}}
/* SHA-256 values, the revision and file names are long inline code: let them wrap in running text. */
.prose p code, .prose li code {overflow-wrap: anywhere !important; word-break: break-all !important;}
"""

with gr.Blocks(title="2605.05755: transformer vs. SARSA / actor-critic") as demo:
    gr.Markdown(INTRO, elem_id="intro")
    with gr.Row():
        algo = gr.Radio([("SARSA", "sarsa"), ("Actor-critic", "ac")], value="sarsa", label="Algorithm")
        budget = gr.Radio([100, 500, 1000, 5000], value=5000, label="Training budget K (tasks)")
        seed = gr.Radio([0, 1, 2, 3, 4], value=2, label="Training seed (the paper's is 2)")
    with gr.Tab("Returns"):
        gr.Markdown("### Returns side by side\nThe trained transformer and the classical update it imitates, run in "
                    "context on the same task with the same random streams.")
        with gr.Row():
            env = gr.Radio([("Random MDP (the paper's test family)", "random"), ("3x3 cliff walk (SARSA only)", "cliff")],
                           value="random", label="Task")
            task = gr.Number(value=0, precision=0, minimum=0, maximum=999, label="Task number (0-999)",
                             info="Random MDP: test MDP i of the authors' evaluation; 0-99 are the committed ones. "
                                  "Cliff walk: the seed of its random features.")
        run = gr.Button("Run transformer and teacher", variant="primary")
        gr.Markdown("Changing a selection reruns this view. SARSA takes well under a second. Actor-critic runs "
                    "3000 updates per curve, about 10 s per curve on this free CPU Space; the transformer's curve "
                    "shows first. Runs already done on this server show at once.")
        returns_plot = gr.Plot(label="Return against in-context update", show_label=False, format="png")
        returns_md = gr.Markdown()
    with gr.Tab("Blocks"):
        gr.Markdown("### Learned blocks against the construction\nThe learned effective blocks P12 and V21 of the "
                    "selected checkpoint next to the paper's closed-form construction.")
        blocks_plot = gr.Plot(label="Effective blocks", show_label=False, format="png")
        blocks_md = gr.Markdown()
        conv_plot = gr.Plot(label="Convergence with K", show_label=False, format="png")
    with gr.Tab("Sources"):
        source_md = gr.Markdown()

    selection = [algo, budget, seed]
    run_args = dict(fn=run_returns, inputs=selection + [env, task], outputs=[returns_plot, returns_md],
                    concurrency_limit=1, concurrency_id="returns")  # one closed-loop run at a time (core.TORCH_RNG_LOCK)
    views = dict(fn=update_views, inputs=selection, outputs=[blocks_plot, conv_plot, blocks_md, source_md])
    run.click(**run_args)
    task.submit(**run_args)
    env.change(**run_args)
    # The fast views are registered before the closed-loop run. A selection change starts its listeners in the order
    # they are registered, and a listener that waits for the busy closed-loop slot held back the ones after it:
    # registered after the run, the Sources view took 22 s behind an actor-critic run on the Space (5 s locally);
    # registered first, it takes about 1 s.
    for control in selection:
        control.change(**views)
        control.change(**run_args)
    demo.load(**views)
    demo.load(**run_args)


if __name__ == "__main__":
    demo.launch(css=CSS, theme=gr.themes.Default(primary_hue="blue"), footer_links=["gradio"])
