"""Figures for the README and the Space page: value-token traces per arm and AER per arm (paper vs ours).

Usage: python scripts/plot_results.py EVAL_ROOT SUMMARY_JSON OUT_DIR
  EVAL_ROOT/<ENV>/<arm>.npz   traces (raw_predictions, written_tokens), [steps, 20 streams]
  SUMMARY_JSON                 scripts/aggregate.py output
Writes OUT_DIR/token_traces.{svg,png} and OUT_DIR/aer_by_arm.{svg,png}.

aer_by_arm: ours as the 20-stream mean (bar) with every stream's AER as a dot (per_stream_aer in SUMMARY_JSON),
the paper as mean (bar) and population SD (whisker; Table 11 gives no per-stream values). Every bar carries
its value. The y axis starts below 0 so that no whisker is cut.
token_traces: the training-data token range as a band, its maximum as a labelled dashed line, and a label on
the dip at step 1. That dip is the same in every arm: the newest token the model reads at step 1 is the
evaluator's staged leading zero (release alignment: History/context_arrays put a 0 before the first written
token, and the model shifts the tokens once more), so no written token has reached the model yet; the raw
prediction at step 1 is bit-identical across the four arms of each task (checked below).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TASKS = ["MiniGrid-SimpleCrossingS9N3-v0", "MiniGrid-BlockedUnlockPickup-v0"]
ARMS = ["normal", "zero", "frozen", "frozen_final"]
BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1 and 2 (reference palette)
TEXT, TEXT2, GRID, BAND, AXIS = "#191919", "#666666", "#e6e6e6", "#f0f0f0", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.hashsalt": "cvicrl"})


def short(env):
    return env.replace("MiniGrid-", "").replace("-v0", "")


def save(fig, out, name):
    fig.savefig(Path(out, f"{name}.png"), dpi=150, metadata={"Software": None})
    fig.savefig(Path(out, f"{name}.svg"), metadata={"Date": None})


def token_traces(root, summary, out):
    fig, axes = plt.subplots(len(TASKS), len(ARMS), figsize=(12, 5.4), sharex=True, sharey=True)
    for r, env in enumerate(TASKS):
        lo, hi = summary["tasks"][env].get("training_token_range", (None, None))
        step1 = {}
        for c, arm in enumerate(ARMS):
            ax = axes[r, c]
            f = Path(root, env, f"{arm}.npz")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            if lo is not None:
                ax.axhspan(lo, hi, color=BAND, zorder=0)
                ax.axhline(hi, color=TEXT2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
            if r == 0:
                ax.set_title(arm, color=TEXT, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{short(env)}\nvalue token")
            if r == len(TASKS) - 1:
                ax.set_xlabel("interaction step")
            if not f.exists():
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color=TEXT2)
                continue
            z = np.load(f)
            raw, written = z["raw_predictions"], z["written_tokens"]
            step1[arm] = raw[1]
            t = np.arange(raw.shape[0])
            # the 8,000-step lines are drawn as an image inside the SVG (text and axes stay vector)
            ax.plot(t, raw.mean(1), color=ORANGE, linewidth=1.0, rasterized=True,
                    label="raw critic prediction (mean of 20 streams)")
            ax.plot(t, written.mean(1), color=BLUE, linewidth=2.0, rasterized=True,
                    label="written token (mean of 20 streams)")
            if lo is not None and arm == "zero":  # an empty part of the panel near the line
                ax.annotate(f"training max {hi:.3f}", (7950, hi), xytext=(0, -4), textcoords="offset points",
                            ha="right", va="top", fontsize=8, color=TEXT2)
            if r == 0 and arm == "normal":
                ax.annotate("step 1: the model reads the evaluator's\nstaged leading zero, not yet a written\n"
                            "token (the same in every arm)", (1, float(raw[1].mean())), xytext=(700, 0.16),
                            textcoords="data", fontsize=7.5, color=TEXT, va="center",
                            arrowprops={"arrowstyle": "-|>", "color": TEXT2, "lw": 0.8, "shrinkB": 2})
        if len(step1) > 1:  # the dip at step 1 does not depend on the arm
            ref = next(iter(step1.values()))
            assert all(np.array_equal(ref, v) for v in step1.values()), f"{env}: step-1 prediction differs by arm"
    handles, labels = axes[0, 0].get_legend_handles_labels()
    band = plt.Rectangle((0, 0), 1, 1, color=BAND)
    top = plt.Line2D([], [], color=TEXT2, linewidth=0.9, linestyle=(0, (4, 3)))
    fig.legend(handles + [band, top], labels + ["training-data token range", "training-data maximum"],
               loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out, "token_traces")
    plt.close(fig)


def aer_by_arm(summary, out):
    from aggregate import PAPER  # same table as the decision rule
    fig, axes = plt.subplots(1, len(TASKS), figsize=(10, 4.0), sharey=True)
    w = 0.38
    for ax, env in zip(axes, TASKS):
        arms = [a for a in ARMS if a in summary["tasks"][env]["arms"]]
        x = np.arange(len(arms))
        paper = [PAPER[env].get(a, (np.nan, np.nan)) for a in arms]
        S = summary["tasks"][env]["arms"]
        ours = [np.nan if S[a]["aer_mean"] is None else S[a]["aer_mean"] for a in arms]  # null = no completed episode
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
        xp, xo = x - w / 2 - 0.01, x + w / 2 + 0.01
        ax.bar(xp, [p[0] for p in paper], w, yerr=[p[1] for p in paper], color=ORANGE,
               label="paper (Table 11): mean ± population SD", capsize=3,
               error_kw={"elinewidth": 1, "ecolor": TEXT2}, zorder=2)
        ax.bar(xo, ours, w, color=BLUE, label="ours (seed 0, epoch 15): mean of 20 streams", zorder=2)
        for i, a in enumerate(arms):
            v = np.array([np.nan if s is None else s for s in S[a]["per_stream_aer"]], dtype=float)
            jitter = (np.arange(len(v)) / (len(v) - 1) - 0.5) * 0.7 * w  # streams 0-19 spread across the bar
            ax.plot(xo[i] + jitter, v, "o", ms=3.2, color=TEXT, mec="white", mew=0.5, zorder=3,
                    label="ours: one stream's AER (20 per arm)" if i == 0 else None)
            if np.isnan(paper[i][0]):
                ax.text(xp[i], 0.02, "not in\npaper", ha="center", va="bottom", fontsize=7, color=TEXT2)
            else:
                ax.text(xp[i], 1.05, f"{paper[i][0]:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
            if np.isfinite(ours[i]):
                ax.text(xo[i], 1.05, f"{ours[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        ax.set_xticks(x, arms)
        ax.tick_params(axis="x", length=0)
        ax.set_title(short(env), color=TEXT, fontsize=10, pad=16)
        ax.set_ylim(-0.1, 1.12)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("AER (20 streams of 8,000 steps)")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(k) for k in labels if k.startswith("paper")] + \
            [labels.index(k) for k in labels if k.startswith("ours (")] + \
            [labels.index(k) for k in labels if k.startswith("ours:")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "aer_by_arm")
    plt.close(fig)


def main():
    root, summary_path, out = sys.argv[1:4]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    summary = json.loads(Path(summary_path).read_text())
    Path(out).mkdir(parents=True, exist_ok=True)
    token_traces(root, summary, out)
    aer_by_arm(summary, out)


if __name__ == "__main__":
    main()
