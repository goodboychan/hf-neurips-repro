"""Numbers behind the seed explorer: committed per-run rows in, the 40-seed analysis's own functions applied.

Nothing here trains or reruns anything. The inputs are the committed per-run rows of the 40-seed sweep
(results/modal/seeds_cpu2/analysis/runs_long.csv) and of the open lead (results/modal/seeds_cpu2_plr3e-3/analysis/
runs_long.csv: sg_same at policy lr 3e-3, joined with the run-B backprop rows as scripts/lead_policy_lr.py does).
Every definition comes from scripts/analysis_seeds.py, the analysis committed before the runs:

  - mean, SEM and the paired gap with its 95% t-interval: analysis_seeds.paired;
  - SG lr selection on a set of seeds (best mean sg_same reward at step 1000, the author summarizer's rule):
    analysis_seeds.select_lr;
  - every 3-seed subset, the claim's own check (sgprop ahead by more than the combined SEMs, SEM_sgprop +
    SEM_backprop, at every step 400-1000) and "gap at least the paper's at every step 400-1000", at a fixed SG lr
    and with the lr picked on each subset: analysis_seeds.subsets. It returns the subset means and SEMs; the
    per-subset booleans below apply the same comparisons to them, and load() asserts that their shares equal
    the shares subsets() itself returns;
  - the held-out test: select_lr on seeds 0-9, paired on seeds 10-39, decided by analysis_seeds.decide (and, for
    the open lead, by lead_policy_lr.lead_decide, its own rule fixed before those runs).

"Your seeds" uses analysis_seeds.subsets too, on exactly the chosen seeds with k = their number (one subset), so
its check is computed the same way as in the table of all subsets. test_explorer.py checks this for all 9,880
subsets, and checks the shares against the committed subsets.json and the held-out panel against the committed
primary_test.csv.

The always-zero estimator view (README, "What the MSE number measures") reads the committed per-run file
results/mse_baseline/seeds_cpu2_overall.csv (run B, scope "overall": per run and step, the MSE of each estimator and
zero_mse = target_gradient_norm**2, the MSE of an estimator that always outputs zero) and summarizes the chosen seeds
with scripts/mse_baseline.py's own runs() and describe(). It covers run B only: the open-lead runs are not in that
file. test_explorer.py checks it against the committed summary.csv (all 40 seeds) and against the per-run rows.
"""
import functools
import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# In the repo this file sits in <paper>/explorer/; on the Space the paper files are staged next to it.
ROOT = HERE if (HERE / "scripts" / "analysis_seeds.py").exists() else HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))

import analysis_seeds as A  # noqa: E402
import mse_baseline as M  # noqa: E402
from lead_policy_lr import lead_decide  # noqa: E402

STEPS, TEST_STEPS = A.STEPS, A.TEST_STEPS
TI = [STEPS.index(s) for s in TEST_STEPS]
PAPER_GAP_TEST = np.array([A.PAPER_GAP[s] for s in TEST_STEPS])
PAPER_ROWS = np.array([[A.PAPER_R["backprop"][s][0] for s in STEPS],
                       [A.PAPER_R["sgprop"][s][0] for s in STEPS]])     # Table 4 means, 2 x steps
PICK = "pick"   # mode: SG lr chosen on the subset's own seeds

RUN_B = ROOT / "results/modal/seeds_cpu2/analysis"
LEAD = ROOT / "results/modal/seeds_cpu2_plr3e-3/analysis"
MSE_RUNS = ROOT / "results/mse_baseline/seeds_cpu2_overall.csv"     # run B, per run, step and estimator
MSE_SUMMARY = ROOT / "results/mse_baseline/summary.csv"             # written by mse_baseline.py from that file
DATASETS = {
    "plr1e-3": {"label": "Table 4 settings: policy lr 1e-3 for both methods (run B)",
                "analysis_dir": RUN_B,
                "readme_anchor": "run-b-40-seeds-on-cpu"},
    "plr3e-3": {"label": "Open lead: sgprop at policy lr 3e-3, backprop at 1e-3",
                "analysis_dir": LEAD,
                "readme_anchor": "open-lead-sg_same-at-policy-lr-3e-3"},
}


@dataclass
class Mode:
    """All 3-seed subsets under one SG lr mode (a fixed lr, or PICK). Arrays: subsets x steps."""
    sg_m: np.ndarray
    sg_s: np.ndarray
    gap: np.ndarray
    comb: np.ndarray            # combined SEM, SEM_sgprop + SEM_backprop
    check: np.ndarray           # the claim's own check, every step 400-1000
    reach: np.ndarray           # gap at least the paper's, every step 400-1000
    margin: np.ndarray          # min over steps 400-1000 of (gap - paper's gap); >= 0 means reach
    rms: np.ndarray             # RMS difference of the ten means (both rows, steps 200-1000) from Table 4
    lr: np.ndarray              # SG lr used by each subset
    shares_from_subsets: dict   # the two shares as analysis_seeds.subsets returned them


@dataclass
class Data:
    key: str
    label: str
    rw: dict
    lrs: list
    seeds: list
    bp_m: np.ndarray
    bp_s: np.ndarray
    combos: np.ndarray          # subsets x 3, seed numbers
    index: dict                 # (s1, s2, s3) -> row
    modes: dict = field(default_factory=dict)
    subsets_raw: dict = field(default_factory=dict)   # lr -> output of analysis_seeds.subsets


def read_rows(key):
    """Per-run rows (variant, sg_lr, seed, step, reward, mse) of one dataset, from the committed CSV files."""
    run_b = pd.read_csv(RUN_B / "runs_long.csv", dtype={"sg_lr": str})
    if key == "plr1e-3":
        return run_b
    lead = pd.read_csv(LEAD / "runs_long.csv", dtype={"sg_lr": str})
    # As scripts/lead_policy_lr.py: run-B backprop rows (policy lr 1e-3) + the lead's sg_same rows (3e-3).
    return pd.concat([run_b[run_b["variant"] == "backprop"], lead[lead["variant"] == "sg_same"]],
                     ignore_index=True)


def _mode(data, sg_m, sg_s, lr, shares):
    gap = sg_m - data.bp_m
    comb = sg_s + data.bp_s
    check = (gap[:, TI] > comb[:, TI]).all(axis=1)
    reach = (gap[:, TI] >= PAPER_GAP_TEST).all(axis=1)
    margin = (gap[:, TI] - PAPER_GAP_TEST).min(axis=1)
    rms = np.sqrt((((data.bp_m - PAPER_ROWS[0]) ** 2).sum(axis=1)
                   + ((sg_m - PAPER_ROWS[1]) ** 2).sum(axis=1)) / (2 * len(STEPS)))
    return Mode(sg_m, sg_s, gap, comb, check, reach, margin, rms, lr, shares)


@functools.lru_cache(maxsize=None)
def load(key):
    rw = A.wide(read_rows(key), "reward")
    lrs = sorted({lr for v, lr in rw if v == "sg_same"}, key=float)            # as analysis_seeds.full
    bp = rw[("backprop", "none")]
    seeds = sorted(set(bp.index).intersection(*[set(rw[("sg_same", lr)].index) for lr in lrs]))
    raw = {lr: A.subsets(rw, lrs, lr, seeds) for lr in lrs}
    first = raw[lrs[0]]
    combos = np.array(list(itertools.combinations(seeds, 3)))
    assert len(combos) == first["n_subsets"]
    data = Data(key, DATASETS[key]["label"], rw, lrs, seeds, first["bp"][0], first["bp"][1], combos,
                {tuple(int(s) for s in c): i for i, c in enumerate(combos)}, subsets_raw=raw)
    for lr in lrs:
        sm, ss = raw[lr]["selected_sg"]
        data.modes[lr] = _mode(data, sm, ss, np.full(len(combos), lr, dtype=object),
                               {"check": raw[lr]["selected_ahead_beyond_sems_all_steps"],
                                "reach": raw[lr]["selected_gap_ge_paper_all_steps"]})
    # PICK: subsets() returns the means of the lr picked on each subset (the same for every `sel`); the
    # picked lr is the one whose fixed-lr means are those means.
    pm, ps = first["per_subset_sg"]
    match = np.stack([(raw[lr]["selected_sg"][0] == pm).all(axis=1) for lr in lrs], axis=1)
    assert (match.sum(axis=1) >= 1).all()
    picked = np.array(lrs, dtype=object)[match.argmax(axis=1)]
    assert {lr: int((picked == lr).sum()) for lr in lrs} == first["per_subset_lr_counts"]
    data.modes[PICK] = _mode(data, pm, ps, picked,
                             {"check": first["per_subset_ahead_beyond_sems_all_steps"],
                              "reach": first["per_subset_gap_ge_paper_all_steps"]})
    for name, m in data.modes.items():     # the booleans above give the shares subsets() itself returned
        assert m.check.mean() == m.shares_from_subsets["check"], (key, name)
        assert m.reach.mean() == m.shares_from_subsets["reach"], (key, name)
    return data


def your_seeds(key, seeds, mode):
    """The table a paper would print for these seeds, the claim's check step by step, and the paired t-interval."""
    d = load(key)
    seeds = sorted({int(s) for s in seeds})
    if len(seeds) < 2:
        raise ValueError("pick at least 2 seeds")
    if not set(seeds) <= set(d.seeds):
        raise ValueError(f"seeds must be in {d.seeds[0]}-{d.seeds[-1]}")
    scores = None
    if mode == PICK:
        lr, scores = A.select_lr(d.rw, d.lrs, seeds)
    else:
        lr = mode
    one = A.subsets(d.rw, d.lrs, lr, seeds, k=len(seeds))     # exactly one subset: these seeds
    bm, bs = (a[0] for a in one["bp"])
    sm, ss = (a[0] for a in one["per_subset_sg" if mode == PICK else "selected_sg"])
    if mode == PICK:   # select_lr and the per-subset pick inside subsets() must agree
        assert np.array_equal(sm, one["selected_sg"][0][0]), (seeds, lr)
    gap, comb = sm - bm, ss + bs
    t = A.paired(d.rw[("backprop", "none")], d.rw[("sg_same", lr)], seeds).set_index("step")
    rows = []
    for j, s in enumerate(STEPS):
        pb, ps_ = A.PAPER_R["backprop"][s], A.PAPER_R["sgprop"][s]
        rows.append({"step": s, "backprop": bm[j], "backprop_sem": bs[j], "sgprop": sm[j], "sgprop_sem": ss[j],
                     "gap": gap[j], "comb": comb[j], "higher": bool(gap[j] > comb[j]),
                     "reach": bool(gap[j] >= A.PAPER_GAP[s]),
                     "t_lo": t.loc[s, "t_lo"], "t_hi": t.loc[s, "t_hi"],
                     "paper_backprop": pb[0], "paper_backprop_sem": pb[1],
                     "paper_sgprop": ps_[0], "paper_sgprop_sem": ps_[1],
                     "paper_gap": A.PAPER_GAP[s], "paper_comb": pb[1] + ps_[1], "test_step": s in TEST_STEPS})
    test = [r for r in rows if r["test_step"]]
    return {"seeds": seeds, "lr": lr, "scores": scores, "rows": rows,
            "check": all(r["higher"] for r in test), "n_higher": sum(r["higher"] for r in test),
            "reach": all(r["reach"] for r in test), "n_reach": sum(r["reach"] for r in test),
            "check_from_subsets": bool(one["per_subset_ahead_beyond_sems_all_steps" if mode == PICK
                                           else "selected_ahead_beyond_sems_all_steps"]),
            "reach_from_subsets": bool(one["per_subset_gap_ge_paper_all_steps" if mode == PICK
                                           else "selected_gap_ge_paper_all_steps"])}


def among_subsets(key, mode, step):
    """Share statistics over all 3-seed subsets under one mode, and the gap of every subset at one step."""
    d, j = load(key), STEPS.index(step)
    m = d.modes[mode]
    per_step = [{"step": s, "paper_gap": A.PAPER_GAP[s],
                 "share_ge_paper": float((m.gap[:, i] >= A.PAPER_GAP[s]).mean()),
                 "median": float(np.median(m.gap[:, i])), "max": float(m.gap[:, i].max())}
                for i, s in enumerate(STEPS)]
    return {"n": len(d.combos), "n_check": int(m.check.sum()), "n_reach": int(m.reach.sum()),
            "share_check": float(m.check.mean()), "share_reach": float(m.reach.mean()),
            "gaps": m.gap[:, j], "per_step": per_step,
            "lr_counts": ({lr: int((m.lr == lr).sum()) for lr in d.lrs} if mode == PICK else None)}


def subset_row(key, mode, seeds):
    """Row of the all-subsets table for exactly 3 seeds (None otherwise)."""
    d = load(key)
    i = d.index.get(tuple(sorted(int(s) for s in seeds)))
    if i is None:
        return None
    m = d.modes[mode]
    return {"i": i, "gap": m.gap[i], "check": bool(m.check[i]), "reach": bool(m.reach[i]),
            "margin": float(m.margin[i]), "rms": float(m.rms[i]), "lr": m.lr[i],
            "below": [float((m.gap[:, j] < m.gap[i, j]).mean()) for j in range(len(STEPS))]}


def closest(key, mode, by):
    """The 3-seed subset closest to the paper: by="gap" (largest worst-step margin to the paper's gap, steps
    400-1000) or by="rows" (smallest RMS difference of the ten means from Table 4's rows)."""
    d = load(key)
    m = d.modes[mode]
    i = int(m.margin.argmax()) if by == "gap" else int(m.rms.argmin())
    return [int(s) for s in d.combos[i]], {"margin": float(m.margin[i]), "rms": float(m.rms[i]), "lr": m.lr[i]}


@functools.lru_cache(maxsize=None)
def held_out(key):
    """The pre-registered test: SG lr chosen on seeds 0-9, gap on seeds 10-39 (as analysis_seeds.full)."""
    d = load(key)
    sel, scores = A.select_lr(d.rw, d.lrs, A.SELECT_SEEDS)
    t = A.paired(d.rw[("backprop", "none")], d.rw[("sg_same", sel)], A.ESTIMATE_SEEDS)
    t.insert(0, "sg_lr", sel)
    if key == "plr1e-3":
        excluded, helps, text = A.decide(t)
        code = ("ahead_less" if excluded and helps else "excluded" if excluded else "helps" if helps
                else "neither")
    else:
        code, text = lead_decide(t)
    return {"table": t, "sel": sel, "scores": scores, "code": code, "text": text}


# ---------------------------------------------------------------------------------------------------------------
# the always-zero estimator (README, "What the MSE number measures"; run B only)

ZERO_ROWS = (("backprop", "backprop", "none", "backprop"),    # (key, variant, SG lr or None for the chosen one,
             ("sgprop", "sg_same", None, "sgprop"))           #  estimator): each method's MSE in its own runs


@functools.lru_cache(maxsize=None)
def mse_runs():
    """The committed per-run file of scripts/mse_baseline.py (run B, scope overall), as that script reads it."""
    return pd.read_csv(MSE_RUNS, dtype={"sg_lr": str})


def zero_view(seeds, lr):
    """For the chosen seeds: per step 200-1000, backprop's MSE in the backprop runs and sgprop's MSE in the sg_same
    runs at SG lr `lr`, each next to the always-zero estimator of the same runs (zero_mse = ||t||^2), summarized by
    mse_baseline.describe (x10^-3, mean and SEM over the seeds). Also, per run set, the seeds whose MSE is above the
    zero estimator's at every step 200-1000."""
    d = mse_runs()
    seeds = sorted({int(s) for s in seeds})
    out = {"seeds": seeds, "lr": lr, "steps": list(STEPS)}
    for key, variant, fixed_lr, est in ZERO_ROWS:
        per_step, above = [], np.ones(len(seeds), bool)
        for s in STEPS:
            x = M.runs(d, variant, fixed_lr or lr, est, s).loc[seeds]
            per_step.append(M.describe(x))
            above &= (x.mse > x.zero_mse).to_numpy()
        out[key] = per_step
        out[key + "_above_zero_every_step"] = int(above.sum())
    return out
