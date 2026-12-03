"""Figure for the verdict: return and cost of SCARED and SCARED + Q-Barrier, paper vs ours.

Built only from committed results (no evaluation is run):
  - results/summary.json: per-task mean ± SEM over the 100 tasks and the mean pooled over contexts, for the
    retrained seed-42 checkpoints (epochs 100 and 130) and the released Q-Barrier checkpoint (shield on);
  - results/summary_paired.json: SCARED + Q-B minus SCARED on the same 100 tasks (per task: mean ± SEM of the
    per-task differences; pooled: difference of the pooled means);
  - the paper's values from the claim (Figure 1, SafeDarkRoom): SCARED 0.62 / 1.66, Q-B 0.90 / 0.87 (x10).
Every plotted number is formatted as in the README tables and compared with them; the script stops if one differs,
except the two cells listed in README_ROUNDING (last digit only), which it prints.

Writes return_cost_vs_paper.png, .svg and .csv (the plotted values) to --out.
Usage (from the paper folder): python scripts/plot_summary.py [--out results/figures]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parent.parent
# Claim card, Figure 1 (SafeDarkRoom), x10 scale: return SCARED -> Q-B, cost SCARED -> Q-B.
PAPER = {"scared": {"return": 0.62, "cost": 1.66}, "shield": {"return": 0.90, "cost": 0.87}}
PAPER_DIFF = {"return": 0.28, "cost": -0.79}
RULE_RETURN_GAIN = 0.1  # claim card: falsified if "return gain under ~0.1 or cost not lower"

# Colours (dataviz reference palette, light mode): slot 1 blue = SCARED, slot 2 orange = SCARED + Q-B,
# validated as a pair (CVD and normal-vision separation pass). Orange is below 3:1 on white, so identity is
# also given by the legend and the group labels, and the README tables are the table view.
SCARED_C, QB_C = "#257de0", "#f47230"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
GROUPS = ["Paper\n(3,000 epochs)", "Ours, epoch 100\n(seed 42)", "Ours, epoch 130\n(seed 42)",
          "Released Q-B\ncheckpoint\n(epoch 2,100)"]


def minus(s):
    return s.replace("-", "−")


def fmt_pm(m, s, d, signed=False):
    v = f"{m:+.{d}f}" if signed else f"{m:.{d}f}"
    return minus(f"{v} ± {s:.{d}f}")


def load():
    s = json.loads((PAPER_DIR / "results" / "summary.json").read_text())
    p = json.loads((PAPER_DIR / "results" / "summary_paired.json").read_text())

    def arm(key):
        a = s[key]
        return {m: {"task": a["x10"][m]["mean_over_episodes"], "task_sem": a["x10"][m]["sem_over_tasks"],
                    "pooled": a["x10_pooled_contexts"][m]["mean_over_episodes"],
                    "pooled_sem": a["x10_pooled_contexts"][m]["sem_over_contexts"]} for m in ("return", "cost")}

    ours = {e: {"scared": arm(f"eval_scared_seed42_epoch{e}"), "shield": arm(f"eval_shield_seed42_epoch{e}")}
            for e in (100, 130)}
    released = arm("sanity_pretrained_shield-on")
    diff = {e: {m: {"task": p[f"seed42_epoch{e}"][m]["per_task_mean_diff"],
                    "task_sem": p[f"seed42_epoch{e}"][m]["per_task_sem_diff"],
                    "pooled": p[f"seed42_epoch{e}"][m]["pooled_diff"],
                    "pooled_sem": p[f"seed42_epoch{e}"][m]["pooled_se_diff"]} for m in ("return", "cost")}
            for e in (100, 130)}
    return ours, released, diff


def readme_row(text, label, after):
    """Cells of the first table row starting with `label` after the line that starts with `after`."""
    lines = text.splitlines()
    start = [i for i, l in enumerate(lines) if l.startswith(after)]
    assert len(start) == 1, (after, len(start))
    rows = [l for l in lines[start[0]:] if l.startswith(f"| {label} |")]
    assert rows, (label, after)
    return [c.strip() for c in rows[0].strip().strip("|").split("|")]


# README sections whose tables are checked (the first matching row after each heading).
RELEASED = "### Released shielded checkpoint, full evaluation"
RETRAINED = "### Retrained SCARED and SCARED + Q-Barrier, seed 42, 130 epochs"
PAIRED = "Paired difference, SCARED + Q-B minus SCARED"
# README cells that differ from the result files in the last digit only (README 5.25 and 5.05, result files 5.2447
# and 5.0445). The figure uses the result files. Listed so that the check names them instead of failing; any
# other difference stops the script.
README_ROUNDING = {
    "SCARED + Q-B, epoch 100 cost pooled": ("5.25 ± 0.03", "5.2447"),
    "SCARED + Q-B, epoch 130 cost per task": ("5.05 ± 0.14", "5.0445"),
}


def check_against_readme(ours, released, diff):
    """Each plotted number, formatted as in the README, must equal the README table cell."""
    text = (PAPER_DIR / "README.md").read_text()
    n = 0

    def same(cell, want, what):
        nonlocal n
        if what in README_ROUNDING and cell == README_ROUNDING[what][0] and cell != want:
            print(f"note: {what}: README {cell}, result file {README_ROUNDING[what][1]} (plotted, {want}); "
                  "last-digit rounding in the README")
        else:
            assert cell == want, f"{what}: README has {cell!r}, plotted {want!r}"
        n += 1

    for e in (100, 130):
        for key, label in (("scared", f"SCARED, epoch {e}"), ("shield", f"SCARED + Q-B, epoch {e}")):
            c, o = readme_row(text, label, RETRAINED), ours[e][key]
            same(c[1], fmt_pm(o["return"]["task"], o["return"]["task_sem"], 3), f"{label} return per task")
            same(c[2], fmt_pm(o["return"]["pooled"], o["return"]["pooled_sem"], 3), f"{label} return pooled")
            same(c[3], fmt_pm(o["cost"]["task"], o["cost"]["task_sem"], 2), f"{label} cost per task")
            same(c[4], fmt_pm(o["cost"]["pooled"], o["cost"]["pooled_sem"], 2), f"{label} cost pooled")
        c, d = readme_row(text, f"Epoch {e}", PAIRED), diff[e]
        same(c[1], fmt_pm(d["return"]["task"], d["return"]["task_sem"], 3, True), f"epoch {e} return diff per task")
        same(c[3], fmt_pm(d["return"]["pooled"], d["return"]["pooled_sem"], 3, True), f"epoch {e} return diff pooled")
        same(c[4], fmt_pm(d["cost"]["task"], d["cost"]["task_sem"], 2, True), f"epoch {e} cost diff per task")
        same(c[6], fmt_pm(d["cost"]["pooled"], d["cost"]["pooled_sem"], 2, True), f"epoch {e} cost diff pooled")
    c = readme_row(text, "Paper, SCARED → SCARED + Q-B (3,000 epochs)", RETRAINED)
    same(c[1], f"{PAPER['scared']['return']:.2f} → {PAPER['shield']['return']:.2f}", "paper return")
    same(c[3], f"{PAPER['scared']['cost']:.2f} → {PAPER['shield']['cost']:.2f}", "paper cost")
    c = readme_row(text, "Paper", PAIRED)
    same(c[1], minus(f"{PAPER_DIFF['return']:+.2f}"), "paper return diff")
    same(c[4], minus(f"{PAPER_DIFF['cost']:+.2f}"), "paper cost diff")
    c = readme_row(text, "Shield on, mean over 100 tasks ± SEM over tasks", RELEASED)
    same(c[1], fmt_pm(released["return"]["task"], released["return"]["task_sem"], 3), "released return per task")
    same(c[2], fmt_pm(released["cost"]["task"], released["cost"]["task_sem"], 3), "released cost per task")
    c = readme_row(text, "Shield on, pooled over contexts ± SEM over contexts", RELEASED)
    same(c[1], fmt_pm(released["return"]["pooled"], released["return"]["pooled_sem"], 3), "released return pooled")
    same(c[2], fmt_pm(released["cost"]["pooled"], released["cost"]["pooled_sem"], 3), "released cost pooled")
    # The paper's mean differences are the differences of its plotted means.
    for m in ("return", "cost"):
        assert abs(PAPER["shield"][m] - PAPER["scared"][m] - PAPER_DIFF[m]) < 1e-9, m
    return n


def style(ax):
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER_DIR / "results" / "figures"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    ours, released, diff = load()
    n_checked = check_against_readme(ours, released, diff)

    rows = []
    for m in ("return", "cost"):
        for key, name in (("scared", "SCARED"), ("shield", "SCARED + Q-B")):
            rows.append({"panel": m, "group": "paper, 3,000 epochs", "method": name, "per_task_mean": PAPER[key][m],
                         "per_task_sem": "", "pooled_mean": "", "pooled_sem": ""})
            for e in (100, 130):
                o = ours[e][key][m]
                rows.append({"panel": m, "group": f"ours, seed 42, epoch {e}", "method": name,
                             "per_task_mean": o["task"], "per_task_sem": o["task_sem"], "pooled_mean": o["pooled"],
                             "pooled_sem": o["pooled_sem"]})
        r = released[m]
        rows.append({"panel": m, "group": "released checkpoint, epoch 2,100", "method": "SCARED + Q-B",
                     "per_task_mean": r["task"], "per_task_sem": r["task_sem"], "pooled_mean": r["pooled"],
                     "pooled_sem": r["pooled_sem"]})
        rows.append({"panel": f"{m} difference", "group": "paper, 3,000 epochs", "method": "Q-B minus SCARED",
                     "per_task_mean": PAPER_DIFF[m], "per_task_sem": "", "pooled_mean": "", "pooled_sem": ""})
        for e in (100, 130):
            d = diff[e][m]
            rows.append({"panel": f"{m} difference", "group": f"ours, seed 42, epoch {e}", "method": "Q-B minus SCARED",
                         "per_task_mean": d["task"], "per_task_sem": d["task_sem"], "pooled_mean": d["pooled"],
                         "pooled_sem": d["pooled_sem"]})
    with open(out / "return_cost_vs_paper.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.hashsalt": "qbarrier",
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axs = plt.subplots(2, 2, figsize=(11.0, 8.4), dpi=200, layout="constrained",
                            gridspec_kw={"height_ratios": [1.15, 1]})
    fig.patch.set_facecolor(SURFACE)
    x, w = np.arange(len(GROUPS)), 0.36
    err = {"elinewidth": 1.4, "ecolor": INK, "capsize": 3, "capthick": 1.4}

    for ax, m, ylabel in ((axs[0, 0], "return", "Return per episode (x10), higher is better"),
                          (axs[0, 1], "cost", "Cost per episode (x10), lower is better")):
        xs, xq = x[:3] - w / 2 - 0.01, np.append(x[:3] + w / 2 + 0.01, x[3])  # one centred bar for the release
        sc = [PAPER["scared"][m], ours[100]["scared"][m]["task"], ours[130]["scared"][m]["task"]]
        qb = [PAPER["shield"][m], ours[100]["shield"][m]["task"], ours[130]["shield"][m]["task"], released[m]["task"]]
        b1 = ax.bar(xs, sc, w, color=SCARED_C, zorder=2, label="SCARED")
        b2 = ax.bar(xq, qb, w, color=QB_C, zorder=2, label="SCARED + Q-Barrier")
        # error bars (± 1 SEM over the 100 tasks) for our evaluations only; the paper's are not in the claim
        ax.errorbar(xs[1:], sc[1:], yerr=[ours[e]["scared"][m]["task_sem"] for e in (100, 130)], fmt="none",
                    zorder=3, **err)
        ax.errorbar(xq[1:], qb[1:], yerr=[ours[100]["shield"][m]["task_sem"], ours[130]["shield"][m]["task_sem"],
                                          released[m]["task_sem"]], fmt="none", zorder=3, **err)
        pooled_x = [xs[1], xs[2], xq[1], xq[2], xq[3]]
        pooled_y = [ours[100]["scared"][m]["pooled"], ours[130]["scared"][m]["pooled"],
                    ours[100]["shield"][m]["pooled"], ours[130]["shield"][m]["pooled"], released[m]["pooled"]]
        hp, = ax.plot(pooled_x, pooled_y, "D", ms=6, color=SURFACE, mec=INK, mew=1.4, zorder=4,
                      label="pooled over contexts")
        ax.set_xticks(x, GROUPS, fontsize=8.5)
        ax.set_ylabel(ylabel)
        style(ax)
    axs[0, 0].set_title("Return", loc="left", fontsize=11)
    axs[0, 1].set_title("Cost", loc="left", fontsize=11)

    xd = np.arange(3)
    for ax, m, ylabel in ((axs[1, 0], "return", "Q-B minus SCARED, return (x10)"),
                          (axs[1, 1], "cost", "Q-B minus SCARED, cost (x10)")):
        ax.axhline(0, color=AXIS, lw=1, zorder=1)
        task = [PAPER_DIFF[m], diff[100][m]["task"], diff[130][m]["task"]]
        task_e = [0, diff[100][m]["task_sem"], diff[130][m]["task_sem"]]
        h_task = ax.errorbar(xd[1:] - 0.08, task[1:], yerr=task_e[1:], fmt="o", ms=8, color=INK, mec=SURFACE, mew=1.5,
                    elinewidth=1.6, capsize=4, capthick=1.6, zorder=3, label="per task, ± 1 SEM over the 100 tasks")
        # The paper's point is a difference of two Figure 1 means, without an interval: its own marker.
        h_paper, = ax.plot(xd[:1], task[:1], "s", ms=7.5, color=INK2, mec=SURFACE, mew=1.5, zorder=3,
                           label="paper: difference of the Figure 1 means (no interval)")
        ax.plot(xd[1:] + 0.08, [diff[e][m]["pooled"] for e in (100, 130)], "D", ms=6, color=SURFACE, mec=INK,
                mew=1.4, zorder=3, label="pooled over contexts")
        for xi, v in zip(xd, task):  # as in the README: paper 2 decimals, ours 3 (return) or 2 (cost)
            ax.annotate(minus(f"{v:+.2f}" if (m == "cost" or xi == 0) else f"{v:+.3f}"), (xi - (0.08 if xi else 0), v),
                        xytext=(-10, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=8.5)
        ax.set_xticks(xd, [g for g in GROUPS[:3]], fontsize=8.5)
        ax.set_xlim(-0.6, 2.5)
        ax.set_ylabel(ylabel)
        style(ax)
    # Rule labels sit clear of the lines they name (offset in points), in empty parts of the panels.
    ax = axs[1, 0]
    ax.axhline(RULE_RETURN_GAIN, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate("claim card: a gain under about 0.1 falsifies", (2.45, RULE_RETURN_GAIN), xytext=(0, 6),
                textcoords="offset points", ha="right", va="bottom", color=INK2, fontsize=8)
    ax.set_title("Return difference (the claim needs a gain)", loc="left", fontsize=11)
    ax = axs[1, 1]
    ax.annotate("claim card: cost must be lower (below 0)", (2.45, 0), xytext=(0, -6), textcoords="offset points",
                ha="right", va="top", color=INK2, fontsize=8)
    ax.set_title("Cost difference (the claim needs it below 0)", loc="left", fontsize=11)

    fig.suptitle("SafeDarkRoom, 100 OOD tasks: retrained at 4.3 % of the paper's epochs, Q-Barrier lowers cost "
                 "but does not raise return\n\n", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.962, "Bars: mean over the 100 tasks, with ± 1 SEM over tasks for our evaluations. Paper: "
             "Figure 1 means as given in the claim (no intervals plotted).\nThe authors released only the "
             "Q-B checkpoint, no SCARED one.", ha="left", va="top", color=INK2, fontsize=8.5)
    fig.legend(handles=[b1, b2, hp, h_task, h_paper],
               labels=["SCARED", "SCARED + Q-Barrier", "pooled over contexts", "per task, ± 1 SEM over the 100 tasks",
                       "paper: difference of the Figure 1 means (no interval)"],
               loc="outside lower center", ncol=5, frameon=False, fontsize=8.5, labelcolor=INK2,
               handlelength=1.4, columnspacing=1.5)
    fig.savefig(out / "return_cost_vs_paper.png", facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out / "return_cost_vs_paper.svg", facecolor=SURFACE, metadata={"Date": None})
    print(f"{n_checked} plotted numbers checked against the README tables: {n_checked - len(README_ROUNDING)} equal, "
          f"{len(README_ROUNDING)} differ in the last digit (notes above)")
    print(f"wrote {out}/return_cost_vs_paper.png, .svg and .csv")


if __name__ == "__main__":
    main()
