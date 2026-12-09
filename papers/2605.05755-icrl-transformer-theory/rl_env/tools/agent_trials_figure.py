"""Figure of the frontier-agent trials: agent time, input and output tokens, and cost per trial and model.

    python -I rl_env/tools/agent_trials_figure.py [--out rl_env/results/agent_trials]

Reads validation/agent_trials.json (from tools/agent_trials_table.py) and writes OUT.png. One panel per measure,
each with its own y axis; one column per task, grouped by setting; one marker per model (colour and shape).
A trial with reward below 1.0 is drawn hollow and labelled with its reward.
Plotting environment: env/requirements-plot.txt.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RL_ENV = Path(__file__).resolve().parents[1]
# Categorical slots 1-3 of the reference palette (validated: CVD and normal-vision floors pass on white;
# orange and aqua are below 3:1 contrast, so shapes, a legend and the table in validation/agent_trials.md carry
# identity too).
STYLE = {
    "anthropic/claude-opus-5-5": ("claude-opus-5-5", "#257de0", "o"),
    "openai/gpt-6.2-astra": ("gpt-6.2-astra", "#f47230", "s"),
    "subq/subq-savant-1.4": ("subq-savant-1.4", "#00b894", "^"),
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SETTING_ORDER = [
    ("actor-critic", "mean", "discounted"), ("actor-critic", "mean", "raw"),
    ("actor-critic", "sum", "discounted"), ("actor-critic", "sum", "raw"),
    ("sarsa", "mean", "discounted"), ("sarsa", "mean", "raw"),
    ("sarsa", "sum", "discounted"), ("sarsa", "sum", "raw"),
]
PANELS = [
    ("agent_seconds", "agent time (s)", 1.0),
    ("input_tokens", "input tokens (thousands)", 1e-3),
    ("output_tokens", "output tokens (thousands,\nreasoning included)", 1e-3),
    ("cost_usd", "cost (USD)", 1.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RL_ENV / "results" / "agent_trials")
    args = ap.parse_args()
    recs = json.loads((RL_ENV / "validation" / "agent_trials.json").read_text())
    setting = {r["task"]: (r["algorithm"], r["normalization"], r["next_features"]) for r in recs}
    tasks = sorted(setting, key=lambda t: (SETTING_ORDER.index(setting[t]), t.startswith("paper"), t))
    xpos = {t: i for i, t in enumerate(tasks)}
    models = [m for m in STYLE if any(r["model"] == m for r in recs)]
    offset = {m: (i - (len(models) - 1) / 2) * 0.24 for i, m in enumerate(models)}

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(11, 9.2), sharex=True)
    for ax, (key, label, scale) in zip(axes, PANELS):
        for m in models:
            name, color, marker = STYLE[m]
            for r in recs:
                if r["model"] != m or r[key] is None:
                    continue
                x, y = xpos[r["task"]] + offset[m], r[key] * scale
                solved = r["reward"] == 1.0
                ax.plot(x, y, marker=marker, ms=7, ls="none", mec="white" if solved else color, mew=1.0 if solved else 1.6,
                        mfc=color if solved else "white", zorder=3)
                if not solved:
                    ax.annotate(f"{r['reward'] or 0:.2f}", (x, y), xytext=(0, 7), textcoords="offset points",
                                ha="center", fontsize=7.5, color=INK)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if key == "cost_usd" and any(r["model"].startswith("subq/") for r in recs):
            ax.text(0.995, 0.96, "subq-savant-1.4: no price in LiteLLM (free preview), so no cost",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
    # setting groups: separators and labels under the task names
    ax = axes[-1]
    ax.set_xticks(range(len(tasks)), tasks, rotation=0, fontsize=8)
    ax.set_xlim(-0.6, len(tasks) - 0.4)
    bounds = []
    for s in SETTING_ORDER:
        idx = [xpos[t] for t in tasks if setting[t] == s]
        if idx:
            bounds.append((min(idx), max(idx), s))
    for a in axes:
        for lo, hi, _ in bounds[1:]:
            a.axvline(lo - 0.5, color=GRID, lw=0.8, zorder=0)
    for lo, hi, s in bounds:
        algo = "AC" if s[0] == "actor-critic" else "SARSA"
        ax.text((lo + hi) / 2, -0.30, f"{algo}\n{s[1]}, {s[2]}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7.5, color=INK2)
    handles = [Line2D([], [], marker=STYLE[m][2], ls="none", ms=7, mfc=STYLE[m][1], mec="white", label=STYLE[m][0])
               for m in models]
    handles.append(Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=INK2, mew=1.6,
                          label="reward below 1.0 (value shown)"))
    n = {m: sum(r["model"] == m for r in recs) for m in models}
    solved = sum(r["reward"] == 1.0 for r in recs)
    fig.suptitle("Frontier agents on the construction tasks: time, tokens and cost per trial", x=0.06, ha="left",
                 fontsize=12, color=INK, y=0.995)
    fig.text(0.06, 0.962, f"terminus-2 (Harbor 0.27.0), one trial per model and task, held-out tasks at L0; "
             f"{solved} of {len(recs)} trials reached reward 1.0 ("
             + ", ".join(f"{STYLE[m][0]}: {n[m]}" for m in models) + " trials)",
             ha="left", fontsize=8.5, color=INK2)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.952), ncol=4, frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.90, bottom=0.11, hspace=0.12)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".png"), dpi=150, metadata={"Software": None})
    print(f"wrote {args.out.with_suffix('.png').name}")


if __name__ == "__main__":
    main()
