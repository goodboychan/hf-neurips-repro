"""Re-run level a (no Modal, CPU, seconds): recompute the tables and the figure from committed CSVs.

Inputs (committed, one row per run and evaluation step, reward and gradient MSE):
  results/modal/seeds_cpu2/analysis/runs_long.csv          the 240 runs of the 40-seed sweep
  results/modal/table4_t4/ours/results/analysis/all_runs_long.csv   the 48 Table 4 runs (T4)

What it runs, unchanged, on those rows instead of on the per-run evaluations.csv files:
  1. scripts/analysis_seeds.py (full analysis): 40-seed tables, primary test, 3-seed subsets, MSE;
  2. scripts/analysis_seeds.py --quick 3e-5 on seeds 0-9 (the table falsify.sh prints);
  3. scripts/aggregate.py: the Table 4 comparison of the 48 T4 runs (compared with the Modal copy
     and with the HF-run copy results/table4_comparison.md: the two sweeps' per-run files are
     byte-identical, so both copies must come out of the script unchanged, verdict lines included);
  4. scripts/plot_gap.py: the figure, drawn from the recomputed files of step 1.
  5. scripts/mse_baseline.py (analysis stage) on its committed per-run files results/mse_baseline/*_overall.csv:
     the always-zero estimator next to backprop and sgprop (report.md, summary.csv; added 3 Dec, post hoc);
  6. scripts/plot_mse.py: the step-1000 MSE figure with the zero estimator (its plotted values).
Every output is compared with the committed copy: text files byte for byte, CSV files value by
value (equal text columns, numbers within 1e-12: x86 and ARM builds of numpy can differ in the
last bit of a float). The script exits 1 if an output does not match.

Usage (from the paper folder):
  pip install -r env/requirements.txt -r env/requirements-analysis.txt   # no torch needed
  python scripts/recompute_from_csv.py [--out local/recompute]
"""
import argparse
import contextlib
import filecmp
import io
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))
import aggregate  # noqa: E402
import analysis_seeds  # noqa: E402
import mse_baseline  # noqa: E402
import plot_gap  # noqa: E402
import plot_mse  # noqa: E402

SEEDS_DIR = PAPER / "results/modal/seeds_cpu2/analysis"
T4_DIR = PAPER / "results/modal/table4_t4/ours/results/analysis"
QUICK_REPORT = PAPER / "results/modal/quick_cpu2_report.md"
FIGURE_CSV = PAPER / "results/figures/gap_vs_paper.csv"
MSE_FIGURE_CSV = PAPER / "results/figures/mse_vs_paper.csv"
BASELINE_DIR = PAPER / "results/mse_baseline"   # derived per-run files and outputs of mse_baseline.py
HF_TABLE4 = PAPER / "results/table4_comparison.md"   # written on the HF T4 sweep (ML Intern)


TOL = 1e-12


def same(new, ref, results):
    """Byte comparison; a CSV file that differs still matches if its text columns are equal
    and its numbers agree within TOL."""
    ok = filecmp.cmp(new, ref, shallow=False)
    note = "identical" if ok else "DIFFERS"
    if not ok and new.suffix == ".csv":
        a, b = pd.read_csv(new), pd.read_csv(ref)
        if a.shape == b.shape and list(a.columns) == list(b.columns):
            num = a.select_dtypes("number").columns
            txt = a.columns.difference(num)
            diff = float((a[num] - b[num]).abs().max().max())
            if a[txt].equals(b[txt]) and diff <= TOL:
                ok, note = True, f"matches (numbers within {diff:.1e})"
            else:
                note += f" (largest numeric difference {diff:.2e})"
    results.append((ok, f"{note:<10} {new.name} vs {ref.relative_to(PAPER)}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER / "local" / "recompute"))
    out = Path(ap.parse_args().out).resolve()
    results = []

    # 1. 40-seed analysis, as analysis_seeds.main() runs it, from the committed rows.
    seeds = pd.read_csv(SEEDS_DIR / "runs_long.csv", dtype={"sg_lr": str})
    a1 = out / "seeds_cpu2_analysis"
    a1.mkdir(parents=True, exist_ok=True)
    seeds.to_csv(a1 / "runs_long.csv", index=False)
    with contextlib.redirect_stdout(io.StringIO()):
        analysis_seeds.full(seeds, [], a1)
    for name in ("runs_long.csv", "gaps_all_seeds.csv", "primary_test.csv", "subsets.json",
                 "report.md"):
        same(a1 / name, SEEDS_DIR / name, results)

    # 2. The falsify.sh table (backprop and sg_same at SG lr 3e-5, seeds 0-9). The committed
    #    report comes from the quick sweep (the same 20 runs, rerun on other containers).
    q = seeds[seeds["seed"].between(0, 9) & seeds["sg_lr"].isin(["none", "3e-5"])]
    a2 = out / "quick"
    a2.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analysis_seeds.quick(q, "3e-5", a2)
    same(a2 / "quick_report.md", QUICK_REPORT, results)

    # 3. Table 4 comparison of the 48 T4 runs: aggregate.main() with its collect() step
    #    replaced by the committed rows (aggregate.py writes them to the same CSV).
    t4 = pd.read_csv(T4_DIR / "all_runs_long.csv", dtype={"sg_lr": str})
    a3 = out / "table4_t4"
    a3.mkdir(parents=True, exist_ok=True)
    aggregate.collect = lambda _sweep_dir: t4.copy()
    cwd, argv = os.getcwd(), sys.argv
    try:
        os.chdir(a3)
        sys.argv = ["aggregate.py", "(committed all_runs_long.csv)"]
        with contextlib.redirect_stdout(io.StringIO()):
            aggregate.main()
    finally:
        os.chdir(cwd)
        sys.argv = argv
    for name in ("all_runs_long.csv", "table4_comparison.md"):
        same(a3 / "results/analysis" / name, T4_DIR / name, results)
    same(a3 / "results/analysis/table4_comparison.md", HF_TABLE4, results)

    # 4. The figure, from the recomputed analysis files.
    sys.argv = ["plot_gap.py", "--analysis-dir", str(a1), "--out", str(out / "figures")]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            plot_gap.main()
    finally:
        sys.argv = argv
    same(out / "figures" / "gap_vs_paper.csv", FIGURE_CSV, results)

    # 5. The zero-estimator analysis, from its committed per-run files (scope overall, every run, step, estimator).
    a5 = out / "mse_baseline"
    mse_baseline.analyze(out=a5, src=BASELINE_DIR)
    for name in ("report.md", "summary.csv"):
        same(a5 / name, BASELINE_DIR / name, results)

    # 6. The MSE figure, from the recomputed 40-seed rows of step 1 and the committed per-run file of step 5.
    sys.argv = ["plot_mse.py", "--analysis-dir", str(a1), "--baseline-dir", str(BASELINE_DIR),
                "--out", str(out / "figures")]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            plot_mse.main()
    finally:
        sys.argv = argv
    same(out / "figures" / "mse_vs_paper.csv", MSE_FIGURE_CSV, results)

    print(buf.getvalue())
    primary = pd.read_csv(a1 / "primary_test.csv", dtype={"sg_lr": str})
    print(f"Primary test (SG lr {primary['sg_lr'].iloc[0]} chosen on seeds 0-9; gap sg_same minus "
          f"backprop on seeds 10-39, n = {primary['n'].iloc[0]}):")
    for r in primary.itertuples():
        print(f"  step {r.step:>4}: gap {r.gap:+.3f}, 95% t-interval [{r.t_lo:+.3f}, {r.t_hi:+.3f}], "
              f"paper {r.paper_gap:+.3f}")
    shown = out.relative_to(PAPER) if out.is_relative_to(PAPER) else out
    print(f"\nRecomputed files in {shown}/; comparison with the committed files:")
    for ok, line in results:
        print(f"  {line}")
    bad = sum(not ok for ok, _ in results)
    print(f"\n{len(results) - bad} of {len(results)} outputs match the committed files.")

    # Summary: the claim's own check and the joint subset statistic, from the recomputed files.
    rule = re.search(r"\*\*Claim's rule \(higher at every step 400-1000\): (holds|does not hold)\*\* "
                     r"\(higher at (\d+) of (\d+) steps\)", buf.getvalue())
    sub = json.loads((a1 / "subsets.json").read_text())
    n = sub["n_subsets"]

    def count(share):
        return f"{round(share * n):,} of {n:,}"

    print("\nSummary (from the recomputed files):")
    print(f"  Claim's own check (sgprop higher than backprop by more than the combined SEMs at every step "
          f"400-1000), falsify.sh table, seeds 0-9, SG lr 3e-5: higher at {rule.group(2)} of {rule.group(3)} "
          f"steps, so the rule {rule.group(1)}.")
    print(f"  The same check on all {n:,} 3-seed subsets of seeds 0-39: holds in "
          f"{100 * sub['selected_ahead_beyond_sems_all_steps']:.1f}% of them at SG lr 3e-5 "
          f"({100 * sub['per_subset_ahead_beyond_sems_all_steps']:.1f}% with the SG lr picked on the same 3 seeds).")
    print(f"  Subsets whose gap reaches the paper's at all four steps 400-1000: "
          f"{count(sub['selected_gap_ge_paper_all_steps'])} at SG lr 3e-5 "
          f"({count(sub['per_subset_gap_ge_paper_all_steps'])} with the SG lr picked on the same 3 seeds).")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
