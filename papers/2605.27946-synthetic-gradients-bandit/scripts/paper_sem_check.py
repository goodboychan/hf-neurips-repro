"""Our held-out gap against the paper's gap, allowing for the paper's own SEMs (review item 1.3).

The pre-registered primary test (scripts/analysis_seeds.py) treats the paper's gap at each step as a
fixed number. The paper's gap is itself a difference of two 3-seed means with SEMs. This script, added
after the results (independent review, cleanroom/review_report.md item 1.3), compares the two gaps as
independent estimates: z = (paper gap - our gap) / sqrt(our SE^2 + paper SE^2), with the paper's SE
taken as sqrt(SEM_sgprop^2 + SEM_backprop^2) from Table 4 and a two-sided normal p-value. Treating the
paper's two rows as independent over-states the paper's SE a little (its seeds were shared), and the
normal approximation is generous to the paper's side, which has only 2 degrees of freedom.

It does not change the pre-registered test or the verdict; it says how firmly each step excludes the
paper's gap. Input: results/modal/seeds_cpu2/analysis/primary_test.csv (committed). No torch.

Usage (from the paper folder): python scripts/paper_sem_check.py
"""
import math
from pathlib import Path

import pandas as pd
from scipy import stats

PAPER_DIR = Path(__file__).resolve().parent.parent
PRIMARY = PAPER_DIR / "results/modal/seeds_cpu2/analysis/primary_test.csv"

# Table 4 (a), mean and SEM over 3 seeds.
TABLE4 = {
    "backprop": {200: (0.186, 0.0043), 400: (0.252, 0.011), 600: (0.363, 0.0091),
                 800: (0.438, 0.012), 1000: (0.521, 0.02)},
    "sgprop": {200: (0.223, 0.015), 400: (0.361, 0.0075), 600: (0.474, 0.0065),
               800: (0.532, 0.013), 1000: (0.602, 0.027)},
}


def main():
    p = pd.read_csv(PRIMARY, dtype={"sg_lr": str})
    print(f"Primary test rows: SG lr {p['sg_lr'].iloc[0]}, held-out seeds, n = {p['n'].iloc[0]}")
    print("| step | our gap | our SE | paper gap | paper SE | z | p (two-sided, normal) |")
    print("|---|---|---|---|---|---|---|")
    for r in p.itertuples():
        if r.step < 400:
            continue
        (mb, sb), (ms, ss) = TABLE4["backprop"][r.step], TABLE4["sgprop"][r.step]
        paper_gap, paper_se = ms - mb, math.hypot(ss, sb)
        our_se = r.gap_sd / math.sqrt(r.n)
        z = (paper_gap - r.gap) / math.hypot(our_se, paper_se)
        pval = 2 * stats.norm.sf(abs(z))
        print(f"| {r.step} | {r.gap:+.3f} | {our_se:.4f} | {paper_gap:+.3f} | {paper_se:.4f} | "
              f"{z:.2f} | {pval:.2g} |")


if __name__ == "__main__":
    main()
