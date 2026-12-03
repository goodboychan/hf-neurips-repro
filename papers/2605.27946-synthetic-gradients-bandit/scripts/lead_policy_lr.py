"""Open lead: does sg_same at policy lr 3e-3 reproduce the paper's Table 4 gap?

`train.py` at the pinned commit keeps DEFAULT_POLICY_LRS = {"backprop": 1e-3, "sg_same": 3e-3, ...}
("their respective best lrs"); the sweep script passes --policy-lr 0.001 to every variant, and App. K.1
says 1e-3 for all methods. This script tests whether sg_same at 3e-3, compared with backprop at 1e-3,
gives the paper's gap. Design and decision rule are in the README ("Open lead: sg_same at policy lr
3e-3"), committed before the runs (independent review, cleanroom/review_report.md, "Not tested").

Rows: the committed backprop rows of run B (results/modal/seeds_cpu2/analysis/runs_long.csv: policy lr
1e-3, seeds 0-39, the same Modal CPU hardware) and the new sg_same rows (modal_app.py::lead_policy_lr,
sweep seeds_cpu2_plr3e-3: policy lr 3e-3, five SG lrs, seeds 0-39). On these rows it runs the
pre-registered 40-seed analysis, scripts/analysis_seeds.py full(), unchanged: SG lr chosen on seeds 0-9
(mean sg_same reward at step 1000), gap sg_same minus backprop on seeds 10-39 paired by seed, 95%
t-intervals; all-seed tables; 3-seed subsets. Then it applies the lead's own decision rule (lead_decide
below) and writes the secondary checks.

Usage (from the paper folder):
  python scripts/lead_policy_lr.py --sweep-dir local/modal/seeds_cpu2_plr3e-3   # after the Modal runs
  python scripts/lead_policy_lr.py                                             # from the committed rows
Outputs: results/modal/seeds_cpu2_plr3e-3/analysis/ (runs_long.csv with the new sg_same rows only,
the analysis_seeds outputs, and lead_decision.md).
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_seeds as A

PAPER_DIR = Path(__file__).resolve().parent.parent
BACKPROP_ROWS = PAPER_DIR / "results/modal/seeds_cpu2/analysis/runs_long.csv"
OUT = PAPER_DIR / "results/modal/seeds_cpu2_plr3e-3/analysis"
SWEEP = "seeds_cpu2_plr3e-3"
POLICY_LR = 0.003


def lead_decide(t):
    """Decision at steps 400-1000 on the held-out seeds, at the SG lr chosen on seeds 0-9."""
    t = t[t["step"].isin(A.TEST_STEPS)]
    ahead = bool((t["t_lo"] > 0).all())
    inside = bool(((t["t_lo"] <= t["paper_gap"]) & (t["paper_gap"] <= t["t_hi"])).all())
    above = t["paper_gap"] > t["t_hi"]
    if ahead and inside:
        return "reproduces", ("reproduces the paper's gap: sgprop ahead at every step 400-1000 (lower 95% "
                              "bound above 0) and the paper's gap inside the 95% interval at every step")
    if ahead and above.any():
        return "ahead_less", (f"sgprop ahead at every step 400-1000, but by less than the paper reports "
                              f"(the paper's gap is above the upper 95% bound at {int(above.sum())} of 4 steps)")
    if above.all():
        return "excluded", ("the paper's gap is above the upper 95% bound at every step 400-1000: policy lr "
                            "3e-3 does not explain the paper's numbers")
    return "mixed", "none of the three outcomes applies; the interval at each step is reported as it is"


def load_new(sweep_dir):
    df, problems = A.load([sweep_dir])
    df["sweep"] = SWEEP
    df = df[df["variant"] == "sg_same"].reset_index(drop=True)
    return df, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", help="local copy of the sweep (evaluations.csv files and manifest.jsonl); "
                                        "without it, the committed runs_long.csv of the sweep is read")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.sweep_dir:
        new, problems = load_new(Path(a.sweep_dir))
        new.to_csv(out / "runs_long.csv", index=False)
    else:
        new = pd.read_csv(OUT / "runs_long.csv", dtype={"sg_lr": str})
        problems = []
    bp = pd.read_csv(BACKPROP_ROWS, dtype={"sg_lr": str})
    bp = bp[bp["variant"] == "backprop"]
    df = pd.concat([bp, new], ignore_index=True)

    with contextlib.redirect_stdout(io.StringIO()):
        A.full(df, problems, out)          # the pre-registered analysis, unchanged

    t = pd.read_csv(out / "primary_test.csv", dtype={"sg_lr": str})
    sel = t["sg_lr"].iloc[0]
    code, text = lead_decide(t)
    sub = json.loads((out / "subsets.json").read_text())
    rw = A.wide(df, "reward")
    sg_held = rw[("sg_same", sel)].loc[lambda d: d.index.isin(list(A.ESTIMATE_SEEDS))]

    md = [f"# Open lead: sg_same at policy lr 3e-3 against backprop at 1e-3", "",
          f"- sg_same rows: sweep {SWEEP}, {new['seed'].nunique()} seeds x {new['sg_lr'].nunique()} SG lrs "
          f"({len(new) // len(A.STEPS)} runs; missing or incomplete: {len(problems)})",
          f"- backprop rows: committed run B ({BACKPROP_ROWS.relative_to(PAPER_DIR)}), policy lr 1e-3, "
          f"{bp['seed'].nunique()} seeds",
          f"- SG lr chosen on seeds 0-9 (mean sg_same reward at step 1000): **{sel}**; full analysis in "
          f"`report.md`", "",
          "## Decision (fixed before the runs)", "",
          "| step | gap (held-out seeds) | 95% t-interval | paper gap | paper gap inside | lower bound > 0 |",
          "|---|---|---|---|---|---|"]
    for r in t[t["step"].isin(A.TEST_STEPS)].itertuples():
        md.append(f"| {r.step} | {r.gap:+.3f} | [{r.t_lo:+.3f}, {r.t_hi:+.3f}] | {r.paper_gap:+.3f} | "
                  f"{'yes' if r.t_lo <= r.paper_gap <= r.t_hi else 'no'} | {'yes' if r.t_lo > 0 else 'no'} |")
    md += ["", f"**Outcome: {code}**: {text}.", "",
           "## Secondary checks (descriptive, not part of the decision)", "",
           f"sg_same row at SG lr {sel}, held-out seeds (n = {len(sg_held)}), next to the paper's sgprop row:", "",
           "| step | ours, mean | 95% t-interval | paper sgprop | paper inside |", "|---|---|---|---|---|"]
    for s in A.STEPS:
        m, lo, hi = A.t_ci(sg_held[s])
        pm = A.PAPER_R["sgprop"][s][0]
        md.append(f"| {s} | {m:.3f} | [{lo:.3f}, {hi:.3f}] | {pm:.3f} | {'yes' if lo <= pm <= hi else 'no'} |")
    md += ["", f"3-seed subsets of seeds {sub['seeds']} ({sub['n_subsets']:,}): gap at least the paper's at every "
               f"step 400-1000 in {100 * sub['selected_gap_ge_paper_all_steps']:.2f}% (SG lr {sel}) and "
               f"{100 * sub['per_subset_gap_ge_paper_all_steps']:.2f}% (SG lr picked per subset); the claim's own "
               f"check (ahead by more than the combined SEMs at every step 400-1000) in "
               f"{100 * sub['selected_ahead_beyond_sems_all_steps']:.1f}% and "
               f"{100 * sub['per_subset_ahead_beyond_sems_all_steps']:.1f}%.", "",
           "All seeds, every SG lr (paired gap sg_same at policy lr 3e-3 minus backprop at 1e-3, mean and 95% "
           "t-interval; from `gaps_all_seeds.csv`):", "",
           "| SG lr | " + " | ".join(f"step {s}" for s in A.STEPS) + " |", "|---" * 6 + "|"]
    g = pd.read_csv(out / "gaps_all_seeds.csv", dtype={"sg_lr": str})
    for lr, gg in g.groupby("sg_lr", sort=False):
        md.append(f"| {lr} | " + " | ".join(f"{r.gap:+.3f} [{r.t_lo:+.3f}, {r.t_hi:+.3f}]"
                                            for r in gg.itertuples()) + " |")
    md.append("| paper | " + " | ".join(f"{A.PAPER_GAP[s]:+.3f}" for s in A.STEPS) + " |")
    (out / "lead_decision.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
