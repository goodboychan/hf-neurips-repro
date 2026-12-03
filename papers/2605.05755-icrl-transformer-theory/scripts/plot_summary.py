"""Summary figure for the Table 1 claim: how close each learned block gets to the construction, and the returns.

Built only from committed files:
  - results/ours.json: our cosines per (algorithm, seed, K) and the held-out returns at K = 5000;
  - results/authors_saved_metrics.json: the authors' saved run (seed 2), the numbers behind Table 1;
  - results/results.md: the column "Table 1 (printed)", the values as printed in the paper
    (the same values as PAPER_TABLE1 in run_all.py and the README table).

Left two columns: 1 - |cos| (log scale) against the training budget K, per block, one line per seed. A printed
Table 1 value p stands for a cosine in [p - 0.0005, p + 0.0005], drawn as that interval of 1 - cos; the printed
1.000 at K = 5000 means 1 - cos <= 5e-4. The dashed line is the falsification threshold |cos| = 0.99, which the
claim card applies at K = 5000. Four runs converge to the negated construction (cos = -1, a symmetry of the model),
so the figure uses |cos|.
Right column: held-out return at K = 5000 per seed (100 test MDPs), transformer and its teacher, with the oracle
and a random policy as reference lines.

Writes table1_summary.svg, table1_summary.png and table1_summary.csv (the plotted values) to --out.

Usage (from the paper folder; needs numpy and matplotlib, e.g. numpy==2.0.2 matplotlib==3.9.4 from env/):
  python scripts/plot_summary.py [--results results] [--out results/figures]
"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ALGOS = [("sarsa", "SARSA"), ("ac", "Actor-critic")]
BLOCKS = [("P12", "P₁₂"), ("V21", "V̄₂₁")]
BUDGETS = [100, 500, 1000, 5000]
SEEDS = [2, 0, 1, 3, 4]  # 2 = the paper's seed
THRESHOLD = 0.99         # claim card: falsified if |cos| < 0.99 at K = 5000
HALF_ULP = 0.0005        # Table 1 prints three decimals

# Colours (dataviz reference palette, light mode): slot 1 blue for ours, slot 2 orange for the paper,
# slot 3 aqua for the authors' saved run; references are neutral gray. Orange and aqua are below 3:1 on
# white, so they also differ in shape and the README table is the table view.
OURS, PAPER, SAVED = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, REF, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a", "#ffffff"


def printed_table1(results_md):
    """{(algo, block): {K: printed value}} from the 'Table 1 (printed)' column of results.md."""
    out = {}
    for line in results_md.read_text().splitlines():
        m = re.match(r"\| (sarsa|ac) \| (P12|V21) \| (\d+) \| ([0-9.]+) \|", line)
        if m:
            out.setdefault((m[1], m[2]), {})[int(m[3])] = float(m[4])
    assert all(len(out.get((a, b), {})) == len(BUDGETS) for a, _ in ALGOS for b, _ in BLOCKS), out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ours = json.loads((res / "ours.json").read_text())
    saved = json.loads((res / "authors_saved_metrics.json").read_text())
    table1 = printed_table1(res / "results.md")

    rows = []
    for algo, _ in ALGOS:
        for block, _ in BLOCKS:
            for K in BUDGETS:
                p = table1[(algo, block)][K]
                rows.append({"panel": "cosine", "algo": algo, "block": block, "K": K, "series": "table1_printed",
                             "value": p, "one_minus_abs_cos": 1 - p,
                             "lo": max(1 - p - HALF_ULP, 0.0), "hi": 1 - p + HALF_ULP})
                c = saved[algo][str(K)]["cosine"][block]
                rows.append({"panel": "cosine", "algo": algo, "block": block, "K": K, "series": "authors_saved_seed2",
                             "value": c, "one_minus_abs_cos": 1 - abs(c)})
                for s in SEEDS:
                    c = ours[f"{algo}/seed{s}"][str(K)][f"cosine_{block}"]
                    rows.append({"panel": "cosine", "algo": algo, "block": block, "K": K, "series": f"ours_seed{s}",
                                 "value": c, "one_minus_abs_cos": 1 - abs(c)})
        for s in SEEDS:
            h = ours[f"{algo}/seed{s}"]["heldout"]
            for key, name in (("tf_returns", "transformer"), ("teacher_returns", "teacher"),
                              ("oracle_returns", "oracle"), ("random_returns", "random")):
                rows.append({"panel": "return_K5000", "algo": algo, "K": 5000, "series": f"{name}_seed{s}",
                             "value": h[key]})
    with open(out / "table1_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["panel", "algo", "block", "K", "series", "value",
                                           "one_minus_abs_cos", "lo", "hi"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})

    # Numbers quoted in the caption and the README, checked here.
    k5 = [1 - abs(ours[f"{al}/seed{s}"]["5000"][f"cosine_{b}"]) for al, _ in ALGOS for b, _ in BLOCKS for s in SEEDS]
    assert max(k5) < 1e-5 < (1 - THRESHOLD), max(k5)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "svg.hashsalt": "table1",
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(10.0, 6.2), dpi=200, layout="constrained")
    fig.patch.set_facecolor(SURFACE)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05])
    handles = {}
    ylo = 3e-8
    for i, (algo, aname) in enumerate(ALGOS):
        for j, (block, bname) in enumerate(BLOCKS):
            ax = fig.add_subplot(gs[i, j])
            for s in SEEDS:
                y = [1 - abs(ours[f"{algo}/seed{s}"][str(K)][f"cosine_{block}"]) for K in BUDGETS]
                main = s == 2
                h, = ax.plot(BUDGETS, y, color=OURS, lw=2 if main else 1, alpha=1 if main else 0.45,
                             marker="o" if main else None, ms=5, mec=SURFACE, mew=1, zorder=4 if main else 3,
                             label="Ours, seed 2 (the paper's seed)" if main else "Ours, seeds 0, 1, 3, 4")
                handles["ours2" if main else "ours"] = h
            y = [1 - abs(saved[algo][str(K)]["cosine"][block]) for K in BUDGETS]
            handles["saved"], = ax.plot(BUDGETS, y, "D", ms=6, mfc="none", mec=SAVED, mew=1.6, zorder=5,
                                        label="Authors' saved run (seed 2)")
            for K in BUDGETS:
                p = table1[(algo, block)][K]
                if K < 5000:  # interval of +-5e-4 is narrower than the marker on this scale
                    handles["paper"], = ax.plot(K * 1.22, 1 - p, "_", ms=11, mew=3, color=PAPER, zorder=2,
                                                label="Table 1 as printed (1.000 at K = 5,000: bar)")
                else:         # printed 1.000: 1 - cos anywhere in [0, 5e-4]
                    ax.vlines(K * 1.22, ylo, HALF_ULP, color=PAPER, lw=3, capstyle="butt", zorder=2)
            ax.text(3300, 1.4e-7, "Table 1 prints 1.000,\nso 1 − cos ≤ 5e-4", ha="right", va="bottom",
                    color=INK2, fontsize=7.5)
            ax.axhline(1 - THRESHOLD, color=REF, lw=1, ls=(0, (4, 3)), zorder=1)
            if i == 0 and j == 0:
                ax.text(7700, (1 - THRESHOLD) * 1.25, "|cos| = 0.99; above this\nline at K = 5,000: falsified",
                        color=INK2, fontsize=7.5, ha="right", va="bottom")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(ylo, 1.5)
            ax.set_xlim(75, 7800)
            ax.set_xticks(BUDGETS, [f"{K:,}" for K in BUDGETS])
            ax.minorticks_off()
            ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1], ["1e-7", "1e-5", "1e-3", "0.1"])
            ax.set_title(f"{aname}, {bname}", loc="left", fontsize=10)
            if j == 0:
                ax.set_ylabel("1 − |cos| (lower = closer)")
            if i == 1:
                ax.set_xlabel("Training budget K (MDPs)")
            ax.yaxis.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)

        ax = fig.add_subplot(gs[i, 2])
        hs = [ours[f"{algo}/seed{s}"]["heldout"] for s in SEEDS]
        x = np.arange(len(SEEDS))
        oracle, rnd = hs[0]["oracle_returns"], hs[0]["random_returns"]
        assert all(abs(h["oracle_returns"] - oracle) < 1e-12 and abs(h["random_returns"] - rnd) < 1e-12 for h in hs)
        ax.axhline(oracle, color=REF, lw=1, ls=(0, (4, 3)))
        ax.axhline(rnd, color=REF, lw=1, ls=(0, (1, 2)))
        ax.text(len(SEEDS) - 0.55, oracle + 0.012, f"oracle {oracle:.3f}", color=INK2, fontsize=7.5, ha="right")
        ax.text(len(SEEDS) - 0.55, rnd + 0.012, f"random policy {rnd:.3f}", color=INK2, fontsize=7.5, ha="right")
        handles["teacher"], = ax.plot(x + 0.12, [h["teacher_returns"] for h in hs], "s", ms=6, mfc="none",
                                      mec=INK2, mew=1.4, label="Teacher (the online RL algorithm)")
        handles["tf"], = ax.plot(x - 0.12, [h["tf_returns"] for h in hs], "o", ms=7, color=OURS, mec=SURFACE,
                                 mew=1, label="Transformer, K = 5,000 (ours)")
        mt = np.mean([h["tf_returns"] for h in hs])
        mte = np.mean([h["teacher_returns"] for h in hs])
        ax.set_title(f"{aname}: held-out return, K = 5,000", loc="left", fontsize=10)
        ax.text(0.02, 0.60, f"mean over seeds:\ntransformer {mt:.3f}, teacher {mte:.3f}", transform=ax.transAxes,
                color=INK2, fontsize=7.5, va="top")
        ax.set_xticks(x, [f"seed {s}" for s in SEEDS])
        ax.set_xlim(-0.5, len(SEEDS) - 0.5)
        ax.set_ylim(-0.1, 0.6)
        ax.set_ylabel("Return (100 test MDPs)")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)

    fig.suptitle("Learned effective blocks against the closed-form construction (Table 1), five seeds",
                 x=0.01, ha="left", fontsize=11.5, color=INK)
    order = ["ours2", "ours", "saved", "paper", "tf", "teacher"]
    fig.legend(handles=[handles[k] for k in order], loc="outside lower center", ncol=3, frameon=False,
               fontsize=8.5, labelcolor=INK2, handlelength=1.6, columnspacing=1.6)
    fig.savefig(out / "table1_summary.png", facecolor=SURFACE, metadata={"Software": None})
    fig.savefig(out / "table1_summary.svg", facecolor=SURFACE, metadata={"Date": None})
    print(f"largest 1 - |cos| at K = 5000 over 5 seeds and 4 blocks: {max(k5):.2e}")
    print(f"wrote {out}/table1_summary.svg, .png and .csv")


if __name__ == "__main__":
    main()
