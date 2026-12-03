"""Figure for the falsification: the paper's reward gap against ours, per evaluation step.

Built only from the committed 40-seed analysis (results/modal/seeds_cpu2/analysis/):
  - ours: the primary test (primary_test.csv): sg_same minus backprop, paired by seed, on the
    held-out seeds 10-39 at the SG lr selected on seeds 0-9, mean and 95% t-interval;
  - context: the same gap for every 3-seed subset of seeds 0-39 at that lr (runs_long.csv),
    the subsets of plan item 3 of the README;
  - the paper's gap: Table 4, sgprop minus backprop (analysis_seeds.PAPER_GAP), with the paper's own uncertainty:
    the SE of the difference from Table 4's per-arm SEMs, sqrt(SEM_sgprop^2 + SEM_backprop^2), as in
    scripts/paper_sem_check.py and the README (review item 1.3). It is drawn as +- 1 SE, not as a 95% interval:
    with 3 seeds per arm the paper's side has 2 degrees of freedom.
The subtitle gives the joint statistic of plan item 3: how many of those subsets reach the paper's gap at all
four steps 400-1000 together; it is checked against subsets.json of the same analysis.

Writes gap_vs_paper.png, gap_vs_paper.svg and gap_vs_paper.csv (the plotted values) to --out.

Usage (from the paper folder):
  python scripts/plot_gap.py [--analysis-dir results/modal/seeds_cpu2/analysis] [--out results/figures]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_seeds import ESTIMATE_SEEDS, PAPER_GAP, STEPS, TEST_STEPS  # noqa: E402
from paper_sem_check import TABLE4  # noqa: E402


def paper_se(step):
    """SE of the paper's gap at one step, from the two Table 4 SEMs (the arms taken as independent)."""
    (mb, sb), (ms, ss) = TABLE4["backprop"][step], TABLE4["sgprop"][step]
    assert abs((ms - mb) - PAPER_GAP[step]) < 1e-9, step  # the same Table 4 numbers as the analysis
    return float(np.hypot(ss, sb))

# Colours (dataviz reference palette, light mode): slot 1 blue for ours, slot 2 orange for the
# paper; the subset distribution is recessive gray. Orange is below 3:1 on white, so the paper's
# marks also differ in shape and carry a direct label; the README table is the table view.
OURS, PAPER, SUBSET = "#257de0", "#f47230", "#d6d6d6"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"


def subset_gaps(runs, lr, k=3):
    """Gap (sg_same minus backprop, same seeds) of every k-seed subset: combos x steps."""
    def table(variant, sg_lr):
        g = runs[(runs["variant"] == variant) & (runs["sg_lr"] == sg_lr)]
        return g.pivot(index="seed", columns="step", values="reward")[STEPS].sort_index()

    bp, sg = table("backprop", "none"), table("sg_same", lr)
    seeds = bp.index.intersection(sg.index)
    d = (sg.loc[seeds] - bp.loc[seeds]).to_numpy()  # seeds x steps
    combos = np.array(list(itertools.combinations(range(len(seeds)), k)))
    return d[combos].mean(axis=1), seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", default="results/modal/seeds_cpu2/analysis")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    src, out = Path(a.analysis_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    primary = pd.read_csv(src / "primary_test.csv", dtype={"sg_lr": str}).set_index("step")
    lr = primary["sg_lr"].iloc[0]
    runs = pd.read_csv(src / "runs_long.csv", dtype={"sg_lr": str})
    gaps, seeds = subset_gaps(runs, lr)
    n_test = int(primary["n"].iloc[0])
    assert n_test == len(ESTIMATE_SEEDS), (n_test, ESTIMATE_SEEDS)
    # Subsets whose gap reaches the paper's at every step 400-1000 (plan item 3, "selected" lr).
    ti = [STEPS.index(s) for s in TEST_STEPS]
    joint = int((gaps[:, ti] >= np.array([PAPER_GAP[s] for s in TEST_STEPS])).all(axis=1).sum())
    sub = json.loads((src / "subsets.json").read_text())
    assert sub["n_subsets"] == len(gaps) and joint / len(gaps) == sub["selected_gap_ge_paper_all_steps"], sub
    assert len(TEST_STEPS) == 4, TEST_STEPS

    rows = []
    for j, s in enumerate(STEPS):
        g = gaps[:, j]
        q = np.percentile(g, [0, 2.5, 50, 97.5, 100])
        rows.append({"step": s, "sg_lr": lr, "paper_gap": round(PAPER_GAP[s], 6), "paper_se": paper_se(s),
                     "ours_gap": primary.loc[s, "gap"], "ours_t_lo": primary.loc[s, "t_lo"],
                     "ours_t_hi": primary.loc[s, "t_hi"], "ours_n_seeds": n_test,
                     "subsets": len(g), "subset_min": q[0], "subset_p2.5": q[1],
                     "subset_median": q[2], "subset_p97.5": q[3], "subset_max": q[4],
                     "subset_share_ge_paper": float((g >= PAPER_GAP[s]).mean())})
    pd.DataFrame(rows).to_csv(out / "gap_vs_paper.csv", index=False, float_format="%.6f")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.hashsalt": "gap",
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=200, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(len(STEPS))

    vp = ax.violinplot([gaps[:, j] for j in range(len(STEPS))], positions=x, widths=0.62,
                       showextrema=False, showmedians=False)
    for body in vp["bodies"]:
        body.set_facecolor(SUBSET)
        body.set_edgecolor("none")
        body.set_alpha(1.0)
        body.set_zorder(1)
    ax.axhline(0, color=AXIS, lw=1, zorder=2)

    xo = x + 0.30  # our interval sits beside the subset distribution
    ax.vlines(xo, primary.loc[STEPS, "t_lo"], primary.loc[STEPS, "t_hi"], color=OURS, lw=2,
              capstyle="round", zorder=3)
    h_ours, = ax.plot(xo, primary.loc[STEPS, "gap"], "o", ms=8, color=OURS, mec=SURFACE, mew=2,
                      zorder=4, label=f"Ours, held-out seeds {ESTIMATE_SEEDS.start}-"
                                      f"{ESTIMATE_SEEDS.stop - 1}: mean, 95% t-interval")
    ax.vlines(x, [PAPER_GAP[s] - paper_se(s) for s in STEPS], [PAPER_GAP[s] + paper_se(s) for s in STEPS],
              color=PAPER, lw=2, capstyle="round", zorder=4)
    h_paper, = ax.plot(x, [PAPER_GAP[s] for s in STEPS], "D", ms=8, color=PAPER, mec=SURFACE,
                       mew=2, zorder=5, label="Paper, Table 4 (3 seeds): gap ± 1 SE")
    h_sub = ax.fill_between([], [], color=SUBSET, label=f"All {len(gaps):,} 3-seed subsets of "
                                                        f"seeds {seeds.min()}-{seeds.max()}")

    # Selective direct labels at the last step.
    last = len(STEPS) - 1
    ax.annotate("Paper", (x[last], PAPER_GAP[STEPS[last]]), xytext=(9, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.annotate("Ours", (xo[last], primary.loc[STEPS[last], "gap"]), xytext=(9, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9)

    ax.set_xticks(x, [str(s) for s in STEPS])
    ax.set_xlim(-0.55, len(STEPS) - 0.15)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Clean reward gap, sgprop minus backprop")
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"Same-batch sgprop (SG lr {lr}) minus backprop: the paper's gap and ours",
                 loc="left", fontsize=11.5, pad=38)
    reach = "No 3-seed subset reaches" if joint == 0 else f"{joint:,} 3-seed subsets reach"
    ax.text(0, 1.03, "MNIST bandit, Table 4 settings, Modal CPU runs. Gray: spread of what "
            "3 seeds of the released code give.\n"
            f"{reach} the paper's gap at all four steps {TEST_STEPS[0]}–{TEST_STEPS[-1]} "
            f"({joint:,} of {len(gaps):,}).", transform=ax.transAxes, color=INK2, fontsize=9,
            linespacing=1.4)
    fig.legend(handles=[h_paper, h_ours, h_sub], loc="outside lower center", ncol=3,
               frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=1.2, columnspacing=1.6)
    fig.savefig(out / "gap_vs_paper.png", facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out / "gap_vs_paper.svg", facecolor=SURFACE, metadata={"Date": None})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print(f"subsets reaching the paper's gap at all of steps {TEST_STEPS}: {joint} of {len(gaps)}")
    print(f"wrote {out}/gap_vs_paper.png, .svg and .csv")


if __name__ == "__main__":
    main()
