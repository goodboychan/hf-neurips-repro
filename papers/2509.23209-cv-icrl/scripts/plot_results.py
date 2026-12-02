"""Figures for the README: value-token traces per arm and AER per arm (paper vs ours).

Usage: python scripts/plot_results.py EVAL_ROOT SUMMARY_JSON OUT_DIR
  EVAL_ROOT/<ENV>/<arm>.npz   traces (raw_predictions, written_tokens), [steps, 20 streams]
  SUMMARY_JSON                 scripts/aggregate.py output
Writes OUT_DIR/token_traces.png and OUT_DIR/aer_by_arm.png.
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
TEXT, TEXT2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f0f0f0"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def short(env):
    return env.replace("MiniGrid-", "").replace("-v0", "")


def token_traces(root, summary, out):
    fig, axes = plt.subplots(len(TASKS), len(ARMS), figsize=(12, 5.2), sharex=True, sharey=True)
    for r, env in enumerate(TASKS):
        lo, hi = summary["tasks"][env].get("training_token_range", (None, None))
        for c, arm in enumerate(ARMS):
            ax = axes[r, c]
            f = Path(root, env, f"{arm}.npz")
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            if lo is not None:
                ax.axhspan(lo, hi, color=BAND, zorder=0)
            if not f.exists():
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color=TEXT2)
                continue
            z = np.load(f)
            raw, written = z["raw_predictions"], z["written_tokens"]
            t = np.arange(raw.shape[0])
            ax.plot(t, raw.mean(1), color=ORANGE, linewidth=1.0, label="raw critic prediction (mean of 20 streams)")
            ax.plot(t, written.mean(1), color=BLUE, linewidth=2.0, label="written token (mean of 20 streams)")
            if r == 0:
                ax.set_title(arm, color=TEXT, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{short(env)}\nvalue token")
            if r == len(TASKS) - 1:
                ax.set_xlabel("interaction step")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    band = plt.Rectangle((0, 0), 1, 1, color=BAND)
    fig.legend(handles + [band], labels + ["range of value tokens in the training data"], loc="upper center",
               ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(Path(out, "token_traces.png"), dpi=150)
    plt.close(fig)


def aer_by_arm(summary, out):
    from aggregate import PAPER  # same table as the decision rule
    fig, axes = plt.subplots(1, len(TASKS), figsize=(10, 3.6), sharey=True)
    w = 0.38
    for ax, env in zip(axes, TASKS):
        arms = [a for a in ARMS if a in summary["tasks"][env]["arms"]]
        x = np.arange(len(arms))
        paper = [PAPER[env].get(a, (np.nan, np.nan)) for a in arms]
        ours = [{k: (np.nan if summary["tasks"][env]["arms"][a][k] is None else summary["tasks"][env]["arms"][a][k])
                 for k in ("aer_mean", "aer_pop_sd")} for a in arms]  # null = no completed episode
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.bar(x - w / 2 - 0.01, [p[0] for p in paper], w, yerr=[p[1] for p in paper], color=ORANGE,
               label="paper (Table 11)", capsize=3, error_kw={"elinewidth": 1, "ecolor": TEXT2}, zorder=2)
        ax.bar(x + w / 2 + 0.01, [o["aer_mean"] for o in ours], w, yerr=np.nan_to_num([o["aer_pop_sd"] for o in ours]),
               color=BLUE, label="ours (seed 0, epoch 15)", capsize=3,
               error_kw={"elinewidth": 1, "ecolor": TEXT2}, zorder=2)
        for i, a in enumerate(arms):
            if np.isnan(paper[i][0]):
                ax.text(x[i] - w / 2, 0.02, "not in\npaper", ha="center", va="bottom", fontsize=7, color=TEXT2)
            if np.isfinite(ours[i]["aer_mean"]):
                ax.text(x[i] + w / 2, ours[i]["aer_mean"] + ours[i]["aer_pop_sd"] + 0.02, f"{ours[i]['aer_mean']:.2f}",
                        ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, arms)
        ax.set_title(short(env), color=TEXT, fontsize=10)
        ax.set_ylim(0, 1.15)
    axes[0].set_ylabel("AER (mean ± population SD, 20 streams)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(Path(out, "aer_by_arm.png"), dpi=150)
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
