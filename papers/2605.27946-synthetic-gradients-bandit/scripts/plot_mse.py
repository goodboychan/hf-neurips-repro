"""Figure: gradient-estimation MSE at step 1000, paper vs ours, next to the always-zero estimator.

Built only from committed files: the 40-seed runs (results/modal/seeds_cpu2/analysis/runs_long.csv; column mse,
the gradient-estimation MSE against the validation gradient), the derived per-run file of scripts/mse_baseline.py
(results/mse_baseline/seeds_cpu2_overall.csv; column zero_mse = target_gradient_norm**2, the MSE of an estimator
that always outputs 0, same runs and step) and the paper's Table 4 (analysis_seeds.PAPER, mean and SEM over 3
seeds; the paper does not report the target norm). Ours: backprop and sg_same at the SG lr of the primary test
(3e-5), mean and SEM over the 40 seeds 0-39. Ratios are ratios of the means.

Log scale: the zero estimator is about 30 to 440 times below the two MSEs, so dots with ± 1 SEM whiskers, not bars.

Writes mse_vs_paper.svg, mse_vs_paper.png and mse_vs_paper.csv (the plotted values) to --out.
Usage (from the paper folder):
  python scripts/plot_mse.py [--analysis-dir results/modal/seeds_cpu2/analysis]
                             [--baseline-dir results/mse_baseline] [--out results/figures]
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_seeds import PAPER, STEPS  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parent.parent
STEP, SG_LR = 1000, "3e-5"
INK, INK2, AXIS, GRID, SURFACE = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#ffffff"
C_PAPER, C_OURS, C_ZERO = "#f47230", "#257de0", "#666666"  # zero: gray reference mark, not a third category


def sem(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", default=str(PAPER_DIR / "results/modal/seeds_cpu2/analysis"))
    ap.add_argument("--baseline-dir", default=str(PAPER_DIR / "results/mse_baseline"))
    ap.add_argument("--out", default=str(PAPER_DIR / "results/figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(Path(a.analysis_dir) / "runs_long.csv", dtype={"sg_lr": str})
    d = d[d.step == STEP]
    z = pd.read_csv(Path(a.baseline_dir) / "seeds_cpu2_overall.csv", dtype={"sg_lr": str})
    z = z[z.step == STEP]
    j = STEPS.index(STEP)
    rows = []
    for method, variant, lr, est in [("backprop", "backprop", "none", "backprop"),
                                     ("sgprop", "sg_same", SG_LR, "sgprop")]:
        x = d[(d.variant == variant) & (d.sg_lr == lr)].sort_values("seed")
        y = z[(z.variant == variant) & (z.sg_lr == lr) & (z.estimator == est)].sort_values("seed")
        assert list(x.seed) == list(y.seed) == list(range(40)), (variant, lr)
        assert np.array_equal(x.mse.to_numpy(), y.mse.to_numpy())  # same runs, same MSE
        mse = x.mse.to_numpy() * 1e3  # x10^-3, as in the paper's Table 4
        zero = y.zero_mse.to_numpy() * 1e3
        pm, ps = PAPER[method]["mse"][j]
        rows.append({"method": method, "ours_variant": f"{variant}" + ("" if lr == "none" else f" lr {lr}"),
                     "paper_mean": pm, "paper_sem": ps, "ours_mean": float(mse.mean()), "ours_sem": sem(mse),
                     "ours_n_seeds": len(mse), "ours_zero_mean": float(zero.mean()), "ours_zero_sem": sem(zero)})
    t = pd.DataFrame(rows)
    ratio_paper = t.paper_mean[0] / t.paper_mean[1]
    ratio_ours = t.ours_mean[0] / t.ours_mean[1]
    t["ratio_backprop_over_sgprop_paper"] = ratio_paper
    t["ratio_backprop_over_sgprop_ours"] = ratio_ours
    t["ratio_ours_mse_over_zero"] = t.ours_mean / t.ours_zero_mean
    t.to_csv(out / "mse_vs_paper.csv", index=False, float_format="%.4f")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.5, "svg.hashsalt": "mse",
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=200, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    series = [("paper_mean", "paper_sem", C_PAPER, "s", "Paper, Table 4 (3 seeds)"),
              ("ours_mean", "ours_sem", C_OURS, "o", "Ours (40 seeds)"),
              ("ours_zero_mean", "ours_zero_sem", C_ZERO, "D", "Always-zero estimator, same runs (ours)")]
    dx = 0.24
    for k, (col, sem_col, color, marker, label) in enumerate(series):
        xs = np.arange(2) + (k - 1) * dx
        ax.errorbar(xs, t[col], yerr=t[sem_col], fmt=marker, ms=8, color=color, mec=SURFACE, mew=1.5,
                    ecolor=INK2, elinewidth=1, capsize=3, label=label, zorder=3)
        for xi, v in zip(xs, t[col]):
            txt = (f"{v:.1f}" if v < 100 else f"{v:.0f}") if col == "paper_mean" else (
                f"{v:.2f}" if v < 1 else f"{v:.1f}")  # paper as printed
            ax.text(xi + 0.045, v, txt, ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.2, 2000)
    ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30, 100, 300, 1000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100", "300", "1000"])
    ax.set_xlim(-0.5, 1.75)
    ax.set_xticks(np.arange(2), ["backprop", "sgprop (sg_same, SG lr 3e-5)"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("MSE at step 1000 (×10⁻³), log scale")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    zb, zs = t.ratio_ours_mse_over_zero
    ax.text(0.5, 1.3, f"backprop / sgprop:\npaper {ratio_paper:.1f}×, ours {ratio_ours:.1f}×\n\n"
                      f"MSE / always-zero (ours):\nbackprop {zb:.0f}×, sgprop {zs:.0f}×",
            ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_title("Gradient-estimation MSE at step 1000, with an always-zero estimator", loc="left", fontsize=10.5)
    handles = [Line2D([], [], ls="", marker=m, ms=8, color=c, mec=SURFACE, mew=1.5, label=lab)
               for _, _, c, m, lab in series]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper right")
    fig.savefig(out / "mse_vs_paper.png", facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out / "mse_vs_paper.svg", facecolor=SURFACE, metadata={"Date": None})
    print(t.to_string(index=False))
    print(f"wrote {out}/mse_vs_paper.svg, .png and .csv")


if __name__ == "__main__":
    main()
