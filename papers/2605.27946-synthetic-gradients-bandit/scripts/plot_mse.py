"""Figure for the part of the claim that replicates: gradient-estimation MSE at step 1000, paper vs ours.

Built only from the committed 40-seed runs (results/modal/seeds_cpu2/analysis/runs_long.csv; column mse, the
gradient-estimation MSE against the validation gradient) and the paper's Table 4 (analysis_seeds.PAPER, mean and
SEM over 3 seeds). Ours: backprop and sg_same at the SG lr of the primary test (3e-5), mean and SEM over the 40
seeds 0-39, the numbers in the README's MSE table. The ratio is backprop's mean over sgprop's.

Writes mse_vs_paper.svg, mse_vs_paper.png and mse_vs_paper.csv (the plotted values) to --out.
Usage (from the paper folder):
  python scripts/plot_mse.py [--analysis-dir results/modal/seeds_cpu2/analysis] [--out results/figures]
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_seeds import PAPER, STEPS  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parent.parent
STEP, SG_LR = 1000, "3e-5"
INK, INK2, AXIS, GRID, SURFACE = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#ffffff"
C_PAPER, C_OURS = "#f47230", "#257de0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", default=str(PAPER_DIR / "results/modal/seeds_cpu2/analysis"))
    ap.add_argument("--out", default=str(PAPER_DIR / "results/figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(Path(a.analysis_dir) / "runs_long.csv", dtype={"sg_lr": str})
    d = d[d.step == STEP]
    j = STEPS.index(STEP)
    rows = []
    for method, variant, lr in [("backprop", "backprop", "none"), ("sgprop", "sg_same", SG_LR)]:
        x = d[(d.variant == variant) & (d.sg_lr == lr)].sort_values("seed")
        assert list(x.seed) == list(range(40)), (variant, lr, list(x.seed))
        mse = x.mse.to_numpy() * 1e3  # x10^-3, as in the paper's Table 4
        pm, ps = PAPER[method]["mse"][j]
        rows.append({"method": method, "ours_variant": f"{variant}" + ("" if lr == "none" else f" lr {lr}"),
                     "paper_mean": pm, "paper_sem": ps, "ours_mean": float(mse.mean()),
                     "ours_sem": float(mse.std(ddof=1) / np.sqrt(len(mse))), "ours_n_seeds": len(mse)})
    t = pd.DataFrame(rows)
    ratio_paper = t.paper_mean[0] / t.paper_mean[1]
    ratio_ours = t.ours_mean[0] / t.ours_mean[1]
    t["ratio_backprop_over_sgprop_paper"] = ratio_paper
    t["ratio_backprop_over_sgprop_ours"] = ratio_ours
    t.to_csv(out / "mse_vs_paper.csv", index=False, float_format="%.4f")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "svg.hashsalt": "mse",
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    x = np.arange(2)
    w = 0.36
    for k, (col, sem, color, label) in enumerate([("paper_mean", "paper_sem", C_PAPER, "Paper, Table 4 (3 seeds), ± 1 SEM"),
                                                  ("ours_mean", "ours_sem", C_OURS, "Ours (40 seeds), ± 1 SEM")]):
        xs = x + (k - 0.5) * (w + 0.02)
        ax.bar(xs, t[col], w, yerr=t[sem], color=color, label=label, zorder=2, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": INK2})
        for xi, v in zip(xs, t[col]):
            txt = (f"{v:.1f}" if v < 100 else f"{v:.0f}") if col == "paper_mean" else f"{v:.1f}"  # paper as printed
            ax.text(xi, v + 14, txt, ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x, ["backprop", "sgprop (sg_same, SG lr 3e-5)"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("MSE at step 1000 (×10⁻³)")
    ax.set_ylim(0, 450)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.text(1, 150, f"backprop / sgprop\npaper {ratio_paper:.1f}×, ours {ratio_ours:.1f}×", ha="center",
            va="bottom", fontsize=9.5, color=INK)
    ax.set_title("Gradient-estimation MSE at step 1000: the part that replicates", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper right")
    fig.savefig(out / "mse_vs_paper.png", facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out / "mse_vs_paper.svg", facecolor=SURFACE, metadata={"Date": None})
    print(t.to_string(index=False))
    print(f"wrote {out}/mse_vs_paper.svg, .png and .csv")


if __name__ == "__main__":
    main()
