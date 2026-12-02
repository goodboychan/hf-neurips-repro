"""Many-seed analysis of the Table 4 reward claim (backprop vs same-batch sgprop).

The analysis plan was fixed in the README ("Modal rerun and 40 seeds", analysis plan) before
the seeds 3-39 runs were looked at. Metric semantics are those of the authors'
summarize_sweep.py (and of aggregate.py): reward = eval_reward at the checkpoint;
MSE = mean_squared_l2_error at scope "overall" (hidden layers only), backprop estimator rows
for backprop and sgprop rows for sg_same; SEM with ddof = 1.

  1. Per SG lr and step 200-1000: mean reward ± SEM over all seeds, and the paired gap
     (sg_same - backprop, same seed) with a 95% t-interval and a bootstrap interval over seeds.
  2. Primary test: choose the SG lr on seeds 0-9 with the author summarizer's rule (best mean
     final reward, step 1000), then estimate the gap on seeds 10-39 only. Decision at steps
     400-1000, two-sided 95% t-intervals, one per step:
       - upper bound below the paper's gap at every step: the paper's advantage is excluded;
       - lower bound above 0 at every step: sgprop does help;
       - otherwise: a smaller advantage cannot be ruled out.
  3. Explanation: every 3-seed subset of all seeds (paired, same seeds for both methods):
     how often sgprop is ahead by more than the combined SEMs at every step 400-1000, at the
     selected lr and with the lr chosen on the subset itself (the authors' pipeline); how 3-seed
     SEMs compare with the paper's; where the paper's rows fall among 3-seed subset means.
  4. Gradient MSE: the same per-seed table for the part of the claim that replicates.

Usage:
  python analysis_seeds.py --out DIR SWEEP_DIR [SWEEP_DIR ...]       # full analysis
  python analysis_seeds.py --quick LR --out DIR SWEEP_DIR            # gap table at one SG lr
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

STEPS = [200, 400, 600, 800, 1000]
TEST_STEPS = [400, 600, 800, 1000]
SELECT_SEEDS = range(0, 10)
ESTIMATE_SEEDS = range(10, 40)
N_BOOT = 10_000
PAPER = {  # Table 4 (Appendix K.1): mean, SEM over 3 seeds
    "backprop": {"reward": [(0.186, 0.0043), (0.252, 0.011), (0.363, 0.0091), (0.438, 0.012),
                            (0.521, 0.02)],
                 "mse": [(196, 9.6), (222, 20), (290, 15), (335, 28), (380, 15)]},
    "sgprop": {"reward": [(0.223, 0.015), (0.361, 0.0075), (0.474, 0.0065), (0.532, 0.013),
                          (0.602, 0.027)],
               "mse": [(11.5, 1.9), (13.6, 1.5), (17.2, 1.9), (17.4, 0.81), (21.0, 0.73)]},
}
PAPER_R = {k: dict(zip(STEPS, v["reward"])) for k, v in PAPER.items()}
PAPER_GAP = {s: PAPER_R["sgprop"][s][0] - PAPER_R["backprop"][s][0] for s in STEPS}


# ------------------------------------------------------------------------------------------
# Loading

def load(sweeps):
    rows, problems = [], []
    for sweep in map(Path, sweeps):
        for line in (sweep / "manifest.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            if m["variant"] not in ("backprop", "sg_same"):
                continue
            path = sweep / m["output_dir"] / "evaluations.csv"
            if not path.exists():
                problems.append(f"{sweep.name}: {m['output_dir']}: no evaluations.csv")
                continue
            df = pd.read_csv(path)
            if not set(STEPS) <= set(df["step"]):
                problems.append(f"{sweep.name}: {m['output_dir']}: incomplete")
                continue
            est = "backprop" if m["variant"] == "backprop" else "sgprop"
            for s in STEPS:
                at = df[df["step"] == s]
                mse = at[(at["scope"] == "overall") & (at["estimator"] == est)]
                rows.append({"sweep": sweep.name, "variant": m["variant"], "sg_lr": str(m["sg_lr"]),
                             "seed": int(m["seed"]), "step": s,
                             "reward": float(at["eval_reward"].iloc[0]),
                             "mse": float(mse["mean_squared_l2_error"].iloc[0])})
    df = pd.DataFrame(rows)
    dup = df.duplicated(["variant", "sg_lr", "seed", "step"])
    if dup.any():
        raise SystemExit(f"duplicate runs across sweeps: {df[dup].head()}")
    return df, problems


def wide(df, col):
    """{(variant, lr): DataFrame seeds x steps}."""
    out = {}
    for (v, lr), g in df.groupby(["variant", "sg_lr"]):
        out[(v, lr)] = g.pivot(index="seed", columns="step", values=col)[STEPS].sort_index()
    return out


# ------------------------------------------------------------------------------------------
# Statistics

def sem(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def t_ci(x, level=0.95):
    x = np.asarray(x, float)
    n, m = len(x), float(np.mean(x))
    h = stats.t.ppf(0.5 + level / 2, n - 1) * sem(x)
    return m, m - h, m + h


def boot_ci(x, rng, level=0.95):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def paired(bp, sg, seeds=None):
    """Paired gap table (sg - bp) over the seeds both have (optionally restricted)."""
    common = bp.index.intersection(sg.index)
    if seeds is not None:
        common = common[common.isin(list(seeds))]
    rng = np.random.default_rng(0)
    rows = []
    for s in STEPS:
        d = (sg.loc[common, s] - bp.loc[common, s]).to_numpy()
        m, lo, hi = t_ci(d)
        blo, bhi = boot_ci(d, rng)
        rows.append({"step": s, "n": len(d), "backprop": bp.loc[common, s].mean(),
                     "backprop_sem": sem(bp.loc[common, s]), "sg_same": sg.loc[common, s].mean(),
                     "sg_same_sem": sem(sg.loc[common, s]), "gap": m, "gap_sd": d.std(ddof=1),
                     "t_lo": lo, "t_hi": hi, "boot_lo": blo, "boot_hi": bhi,
                     "paper_gap": PAPER_GAP[s]})
    return pd.DataFrame(rows)


def gap_md(t):
    lines = ["| step | n | backprop | sg_same | gap | 95% t-interval | bootstrap 95% | paper gap |",
             "|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| {r.step} | {r.n} | {r.backprop:.3f} ± {r.backprop_sem:.3f} | "
                     f"{r.sg_same:.3f} ± {r.sg_same_sem:.3f} | {r.gap:+.3f} | "
                     f"[{r.t_lo:+.3f}, {r.t_hi:+.3f}] | [{r.boot_lo:+.3f}, {r.boot_hi:+.3f}] | "
                     f"{r.paper_gap:+.3f} |")
    return "\n".join(lines)


def decide(t):
    t = t[t["step"].isin(TEST_STEPS)]
    excluded = bool((t["t_hi"] < t["paper_gap"]).all())
    helps = bool((t["t_lo"] > 0).all())
    if excluded and helps:
        text = ("sgprop is ahead at every step 400-1000, but by less than the paper reports "
                "(the paper's gap is excluded at every step)")
    elif excluded:
        text = ("the paper's advantage is excluded at every step 400-1000 "
                "(upper 95% bound below the paper's gap); no advantage of that size")
    elif helps:
        text = "sgprop does help: lower 95% bound above 0 at every step 400-1000"
    else:
        text = "neither rule applies: a smaller advantage cannot be ruled out"
    return excluded, helps, text


# ------------------------------------------------------------------------------------------
# Full analysis

def select_lr(rw, lrs, seeds):
    scores = {lr: float(rw[("sg_same", lr)].loc[lambda d: d.index.isin(list(seeds)), 1000].mean())
              for lr in lrs}
    return max(scores, key=scores.get), scores


def subsets(rw, lrs, sel, seeds, k=3):
    """All k-seed subsets: the paper's check and the subset spread, as fractions."""
    bp = rw[("backprop", "none")].loc[seeds].to_numpy()          # seeds x steps
    sg = {lr: rw[("sg_same", lr)].loc[seeds].to_numpy() for lr in lrs}
    combos = np.array(list(itertools.combinations(range(len(seeds)), k)))
    ti = [STEPS.index(s) for s in TEST_STEPS]

    def m_s(a):  # a: combos x k x steps
        return a.mean(axis=1), a.std(axis=1, ddof=1) / np.sqrt(k)

    bp_m, bp_s = m_s(bp[combos])
    sg_all = {lr: m_s(sg[lr][combos]) for lr in lrs}
    # author pipeline on each subset: lr with the best mean final reward on those seeds
    finals = np.stack([sg_all[lr][0][:, -1] for lr in lrs], axis=1)
    pick = finals.argmax(axis=1)
    sg_pm = np.stack([sg_all[lr][0] for lr in lrs], axis=1)[np.arange(len(combos)), pick]
    sg_ps = np.stack([sg_all[lr][1] for lr in lrs], axis=1)[np.arange(len(combos)), pick]
    out = {"n_subsets": len(combos), "seeds": f"{min(seeds)}-{max(seeds)}"}
    for tag, (sm, ss) in {"selected": sg_all[sel], "per_subset": (sg_pm, sg_ps)}.items():
        gap = sm - bp_m
        ahead = (gap[:, ti] > (ss + bp_s)[:, ti]).all(axis=1)
        out[f"{tag}_ahead_beyond_sems_all_steps"] = float(ahead.mean())
        out[f"{tag}_gap_ge_paper_all_steps"] = float(
            (gap[:, ti] >= np.array([PAPER_GAP[s] for s in TEST_STEPS])).all(axis=1).mean())
        out[f"{tag}_sg"] = (sm, ss)
    out["per_subset_lr_counts"] = {lrs[i]: int((pick == i).sum()) for i in range(len(lrs))}
    out["bp"] = (bp_m, bp_s)
    return out


def spread_md(name, means, sems, paper):
    lines = [f"| {name} | step | paper mean | 3-seed means: min / 2.5% / 97.5% / max | paper "
             "percentile | paper SEM | 3-seed SEM median (5%-95%) | median / paper | "
             "share of subsets with SEM <= paper |", "|---|---|---|---|---|---|---|---|---|"]
    for j, s in enumerate(STEPS):
        pm, ps = paper[s]
        mm, ss = means[:, j], sems[:, j]
        q = np.percentile(mm, [2.5, 97.5])
        lines.append(
            f"| | {s} | {pm:.3f} | {mm.min():.3f} / {q[0]:.3f} / {q[1]:.3f} / {mm.max():.3f} | "
            f"{100 * (mm < pm).mean():.1f}% | {ps:.4f} | {np.median(ss):.4f} "
            f"({np.percentile(ss, 5):.4f}-{np.percentile(ss, 95):.4f}) | "
            f"{np.median(ss) / ps:.1f}x | {100 * (ss <= ps).mean():.1f}% |")
    return "\n".join(lines)


def full(df, problems, out):
    rw, mw = wide(df, "reward"), wide(df, "mse")
    lrs = sorted({lr for v, lr in rw if v == "sg_same"}, key=float)
    bp = rw[("backprop", "none")]
    md = ["# Many-seed analysis: backprop vs same-batch sgprop (Table 4 settings)", "",
          f"- Sweeps: {', '.join(sorted(df['sweep'].unique()))}",
          f"- Seeds per setting: " + ", ".join(
              f"{v}{'' if lr == 'none' else ' ' + lr}: {len(w)}" for (v, lr), w in sorted(rw.items())),
          f"- Missing or incomplete runs: {len(problems)}"]
    md += [f"  - {p}" for p in problems]
    md += ["- Intervals: 95% t-interval and percentile bootstrap (10,000 resamples of seeds) of the "
           "paired per-seed gap sg_same - backprop; mean ± SEM elsewhere.", ""]

    # 1. all seeds, every lr
    md += ["## 1. All seeds, every SG learning rate", ""]
    tables = []
    for lr in lrs:
        t = paired(bp, rw[("sg_same", lr)])
        t.insert(0, "sg_lr", lr)
        tables.append(t)
        md += [f"### sg_same lr {lr}", "", gap_md(t), ""]
    pd.concat(tables).to_csv(out / "gaps_all_seeds.csv", index=False)

    # 2. primary test
    sel, scores = select_lr(rw, lrs, SELECT_SEEDS)
    t = paired(bp, rw[("sg_same", sel)], ESTIMATE_SEEDS)
    t.insert(0, "sg_lr", sel)
    t.to_csv(out / "primary_test.csv", index=False)
    excluded, helps, text = decide(t)
    md += ["## 2. Primary test (SG lr chosen on seeds 0-9, gap estimated on seeds 10-39)", "",
           "Selection (author summarizer rule, mean sg_same reward at step 1000 over seeds 0-9): "
           + ", ".join(f"{lr}: {scores[lr]:.3f}" for lr in lrs) + f" -> **{sel}**", "",
           gap_md(t), "",
           f"- Upper 95% bound below the paper's gap at every step 400-1000: {excluded}",
           f"- Lower 95% bound above 0 at every step 400-1000: {helps}",
           f"- **Result: {text}.**", ""]

    # 3. 3-seed subsets
    seeds = sorted(set(bp.index).intersection(*[set(rw[("sg_same", lr)].index) for lr in lrs]))
    sub = subsets(rw, lrs, sel, seeds)
    md += ["## 3. What 3 seeds of this code can show", "",
           f"All {sub['n_subsets']} subsets of 3 seeds from seeds {sub['seeds']} "
           "(same seeds for both methods, as in the authors' sweep).", "",
           f"- sgprop ahead of backprop by more than the combined SEMs at every step 400-1000 "
           f"(the claim's own check): {100 * sub['selected_ahead_beyond_sems_all_steps']:.1f}% of "
           f"subsets at lr {sel}; {100 * sub['per_subset_ahead_beyond_sems_all_steps']:.1f}% when "
           "the SG lr is chosen on the same 3 seeds (authors' pipeline; lr picks: "
           + ", ".join(f"{k} {v}" for k, v in sub["per_subset_lr_counts"].items()) + ").",
           f"- Subset gap at least the paper's gap at every step 400-1000: "
           f"{100 * sub['selected_gap_ge_paper_all_steps']:.2f}% (lr {sel}); "
           f"{100 * sub['per_subset_gap_ge_paper_all_steps']:.2f}% (lr chosen per subset).", "",
           "Paper rows against 3-seed subset means and SEMs (paper percentile = share of subset "
           "means below the paper's mean):", "",
           spread_md("backprop", *sub["bp"], PAPER_R["backprop"]), "",
           spread_md(f"sgprop (lr {sel})", *sub["selected_sg"], PAPER_R["sgprop"]), "",
           spread_md("sgprop (lr chosen per subset)", *sub["per_subset_sg"], PAPER_R["sgprop"]), ""]
    json.dump({k: v for k, v in sub.items() if not isinstance(v, tuple)},
              open(out / "subsets.json", "w"), indent=2)

    # 4. MSE
    md += ["## 4. Gradient-estimation MSE (x10^-3), all seeds", "",
           "| method | " + " | ".join(f"step {s}" for s in STEPS) + " |", "|---" * 6 + "|"]
    md.append("| backprop | " + " | ".join(
        f"{1e3 * mw[('backprop', 'none')][s].mean():.1f} ± {1e3 * sem(mw[('backprop', 'none')][s]):.1f}"
        for s in STEPS) + " |")
    md.append("| paper backprop | " + " | ".join(f"{m} ± {e}" for m, e in PAPER["backprop"]["mse"]) + " |")
    for lr in lrs:
        w = mw[("sg_same", lr)]
        md.append(f"| sg_same {lr} | " + " | ".join(
            f"{1e3 * w[s].mean():.1f} ± {1e3 * sem(w[s]):.1f}" for s in STEPS) + " |")
    md.append("| paper sgprop | " + " | ".join(f"{m} ± {e}" for m, e in PAPER["sgprop"]["mse"]) + " |")
    md += ["", "Ratio backprop / sg_same of the mean MSE: " + "; ".join(
        f"{lr}: " + ", ".join(f"{mw[('backprop', 'none')][s].mean() / mw[('sg_same', lr)][s].mean():.1f}x"
                              for s in STEPS) for lr in lrs) + " (steps 200-1000; paper about 18x at 1000).", ""]
    (out / "report.md").write_text("\n".join(md))
    print("\n".join(md))


def quick(df, lr, out):
    rw = wide(df, "reward")
    t = paired(rw[("backprop", "none")], rw[("sg_same", lr)])
    t.to_csv(out / "quick_gaps.csv", index=False)
    md = [f"# Quick check: backprop vs sg_same (SG lr {lr}), seeds "
          f"{', '.join(map(str, rw[('backprop', 'none')].index))}", "", gap_md(t), "",
          "Claim's falsification rule (sgprop higher than backprop by more than the combined SEMs "
          "at steps 400-1000):"]
    higher, outside = [], []
    for r in t[t["step"].isin(TEST_STEPS)].itertuples():
        comb = r.backprop_sem + r.sg_same_sem
        higher.append(r.gap > comb)
        outside.append(r.t_hi < r.paper_gap)
        md.append(f"- step {r.step}: gap {r.gap:+.3f}, combined SEM {comb:.3f} -> "
                  f"{'higher' if r.gap > comb else 'NOT higher'} (paper: {r.paper_gap:+.3f}, combined SEM "
                  f"{PAPER_R['sgprop'][r.step][1] + PAPER_R['backprop'][r.step][1]:.3f})")
    md += ["", f"**Claim's rule (higher at every step 400-1000): "
               f"{'holds' if all(higher) else 'does not hold'}** "
               f"(higher at {sum(higher)} of {len(higher)} steps). The paper's gap is above the upper "
               f"95% bound at {sum(outside)} of {len(outside)} steps."]
    (out / "quick_report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweeps", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", metavar="SG_LR")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df, problems = load(a.sweeps)
    df.to_csv(out / "runs_long.csv", index=False)
    if a.quick:
        quick(df, a.quick, out)
    else:
        full(df, problems, out)


if __name__ == "__main__":
    main()
