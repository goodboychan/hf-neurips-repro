"""Figure of the agent trials: agent time, input and output tokens, and cost of every trial, one row per model.

    python -I rl_env/tools/agent_trials_figure.py [--out rl_env/results/agent_trials]

Reads validation/agent_trials.json (from tools/agent_trials_table.py) and writes OUT.png: four panels side by side
(agent time, input tokens, output tokens, cost per trial), each with its own logarithmic x axis; one row per model;
one dot per trial (filled: reward 1.0, hollow: below 1.0) and a black tick at the median. Colour marks the provider
group (Anthropic, OpenAI, other), since more hues would not stay distinguishable; the row label names the model.
The interactive version is tools/agent_trials_html.py. Plotting environment: env/requirements-plot.txt.
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

RL_ENV = Path(__file__).resolve().parents[1]
# Categorical slots 1-3 of the reference palette (validated all-pairs on white; orange and aqua are below 3:1
# contrast, so row labels and the table in validation/agent_trials.md carry identity).
GROUP_COLOR = {"anthropic": "#257de0", "openai": "#f47230", "other": "#00b894"}
GROUP_LABEL = {"anthropic": "Anthropic", "openai": "OpenAI", "other": "SubQ and local Qwen"}
ORDER = [  # model id, label, group
    ("anthropic/claude-fable-5-2", "claude-fable-5-2", "anthropic"),
    ("anthropic/claude-opus-5-5", "claude-opus-5-5", "anthropic"),
    ("anthropic/claude-sonnet-5-5", "claude-sonnet-5-5", "anthropic"),
    ("anthropic/claude-sonnet-5", "claude-sonnet-5", "anthropic"),
    ("anthropic/claude-sonnet-4-6", "claude-sonnet-4-6", "anthropic"),
    ("anthropic/claude-haiku-5-5", "claude-haiku-5-5", "anthropic"),
    ("openai/gpt-6.2-astra", "gpt-6.2-astra", "openai"),
    ("openai/gpt-6.2-sol", "gpt-6.2-sol", "openai"),
    ("openai/gpt-6-luna", "gpt-6-luna", "openai"),
    ("subq/subq-savant-1.4", "subq-savant-1.4", "other"),
    ("local/qwen3-4b-base", "qwen3-4b-base (local)", "other"),
    ("local/qwen3-4b-trained", "qwen3-4b-trained (local)", "other"),
]
NO_PRICE = {"subq/subq-savant-1.4": "free preview", "local/qwen3-4b-base": "local GPU",
            "local/qwen3-4b-trained": "local GPU"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def k_fmt(v, _):
    return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1000:g}K" if v >= 1000 else f"{v:g}"


PANELS = [
    ("agent_seconds", "agent time (s)", lambda v, _: f"{v:g}"),
    ("input_tokens", "input tokens", k_fmt),
    ("output_tokens", "output tokens (reasoning included)", k_fmt),
    ("cost_usd", "cost per trial (USD)", lambda v, _: f"${v:g}"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RL_ENV / "results" / "agent_trials")
    args = ap.parse_args()
    recs = json.loads((RL_ENV / "validation" / "agent_trials.json").read_text())
    models = [m for m in ORDER if any(r["model"] == m[0] for r in recs)]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK,
                         "axes.titlecolor": INK, "axes.titlesize": 9.5})
    height = 1.9 + 0.36 * len(models)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, height), sharey=True)
    for ax, (key, title, fmt) in zip(axes, PANELS):
        # a log axis has no 0: zeros (refused replies give 0 output tokens) sit in a slot left of the smallest value
        positive = [r[key] for r in recs if r["model"] in {m[0] for m in models} and (r[key] or 0) > 0]
        zero_at = min(positive) / 4 if positive else None
        place = lambda v: zero_at if v <= 0 else v  # noqa: E731
        for i, (mid, label, group) in enumerate(models):
            vals = [(r[key], r["reward"] == 1.0) for r in recs if r["model"] == mid and r[key] is not None]
            if not vals:
                ax.text(0.03, i, NO_PRICE.get(mid, "no value"), transform=ax.get_yaxis_transform(), va="center",
                        fontsize=8, color=INK2)
                continue
            c = GROUP_COLOR[group]
            for j, (v, solved) in enumerate(vals):
                ax.plot(place(v), i + ((j % 5) - 2) * 0.07, "o", ms=4.6, mfc=c if solved else "white", mec=c,
                        mew=0.0 if solved else 1.3, alpha=0.75 if solved else 1.0, zorder=3)
            med = statistics.median(v for v, _ in vals)
            ax.plot([place(med)] * 2, [i - 0.3, i + 0.3], color=INK, lw=2, solid_capstyle="round", zorder=4)
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        wide_range = hi / lo > 10 ** 2.5  # past 2.5 decades the 2 and 5 ticks would crowd the labels
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1,) if wide_range else (1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(fmt))
        ax.xaxis.set_minor_formatter(NullFormatter())
        has_zero = any(r[key] == 0 for r in recs if r["model"] in {m[0] for m in models})
        if has_zero:
            ticks = [tk for tk in ax.get_xticks() if zero_at * 2.5 <= tk <= hi]
            ax.set_xticks([zero_at] + ticks, ["0"] + [fmt(tk, None) for tk in ticks])
            ax.set_xlim(lo, hi)
            ax.axvspan(zero_at * 1.7, zero_at * 2.3, color="white", zorder=1)  # a gap marks the break in the axis
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for i in range(len(models)):
            ax.axhline(i, color=GRID, lw=0.6, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(models)), [m[1] for m in models])
    axes[0].set_ylim(len(models) - 0.5, -0.5)
    groups = [g for g in GROUP_COLOR if any(m[2] == g for m in models)]
    handles = [Line2D([], [], marker="o", ls="none", ms=6, mfc=GROUP_COLOR[g], mec=GROUP_COLOR[g], label=GROUP_LABEL[g])
               for g in groups]
    handles += [Line2D([], [], marker="o", ls="none", ms=6, mfc="white", mec=INK2, mew=1.3, label="reward below 1.0"),
                Line2D([], [], color=INK, lw=2, label="median")]
    solved = sum(r["reward"] == 1.0 for r in recs)
    fig.suptitle("Agents on the construction tasks: time, tokens and cost of every trial", x=0.01, y=1 - 0.12 / height,
                 ha="left", va="top", fontsize=12, color=INK)
    fig.text(0.01, 1 - 0.5 / height, f"terminus-2 (Harbor 0.27.0), one trial per model and task, held-out tasks at "
             f"level L0; {solved} of {len(recs)} trials reached reward 1.0. Logarithmic axes.",
             ha="left", va="top", fontsize=8.5, color=INK2)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=len(handles), frameon=False,
               fontsize=8.5)
    fig.subplots_adjust(left=0.13, right=0.99, top=1 - 1.05 / height, bottom=0.78 / height, wspace=0.08)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".png"), dpi=150, metadata={"Software": None})
    print(f"wrote {args.out.with_suffix('.png').name}")


if __name__ == "__main__":
    main()
