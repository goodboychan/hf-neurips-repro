"""What the Table 4 gradient-MSE number measures: the always-zero estimator next to backprop and sgprop.

Post-hoc analysis (added after the results; the point was raised by another hackathon entry). No training runs.

The authors' ablations/mse/train.py (pinned fb5c6e6, evaluate_estimators) compares, at each evaluation step, the
per-sample gradient g_i of each estimator on 256 validation samples with one target t, the exact gradient of the
clean objective over the same 256 samples (exact_clean_target; one target per run and step). It logs, per scope:

  mean_squared_l2_error         (1/N) sum_i ||g_i - t||^2         (the MSE of Table 4 at scope "overall", x10^3)
  target_gradient_norm          ||t||
  mean_estimator_gradient_norm  (1/N) sum_i ||g_i||
  mean_cosine_similarity        (1/N) sum_i <g_i, t> / (||g_i|| ||t||)
  mean_sign_agreement           (1/N) sum_i share of entries with sign(g_i) == sign(t)  (torch.sign; 0 == 0 matches)

An estimator that always outputs zero has (1/N) sum_i ||0 - t||^2 = ||t||^2 = target_gradient_norm**2 at the same
scope. Scope "overall" is the five hidden layers (the action layer excluded), as in the author summarizer.

Two stages:
  derive   download the per-run evaluations.csv files of the sweeps seeds_cpu2 (40 seeds) and table4_t4 (Table 4
           rerun, 3 seeds) from the results dataset at a pinned revision, compare them byte for byte with the local
           copies in local/modal/ when present, and write one small CSV per sweep (scope "overall", one row per run,
           step and estimator) to results/mse_baseline/. Each derived CSV is checked against the committed per-run
           rows (reward and MSE) of the earlier analyses.
  analyze  read only those derived CSVs and write results/mse_baseline/report.md and summary.csv. Every number of
           the report can be recomputed from the derived CSVs without the Hub (scripts/recompute_from_csv.py does).

Usage (from the paper folder):
  python scripts/mse_baseline.py                  # derive (needs the Hub) then analyze
  python scripts/mse_baseline.py --analyze-only   # analyze the committed derived CSVs
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parent
sys.path.insert(0, str(HERE))
from analysis_seeds import PAPER, STEPS  # noqa: E402

REPO = "chans/sgprop-mnist-bandit-repro"
REVISION = "043c5a5ed049fd70fa7f783a81f00a91a2f30572"
SWEEPS = ("seeds_cpu2", "table4_t4")
ALL_STEPS = [1] + STEPS  # every evaluation step the runs log
OUT = PAPER_DIR / "results/mse_baseline"
HUB_DIR = PAPER_DIR / "local/mse_baseline_hub"   # download target (gitignored)
LOCAL_COPIES = PAPER_DIR / "local"               # local/modal/<sweep>/... when present (gitignored)
COMMITTED_ROWS = {  # earlier per-run rows (reward, MSE of the run's own estimator), committed
    "seeds_cpu2": PAPER_DIR / "results/modal/seeds_cpu2/analysis/runs_long.csv",
    "table4_t4": PAPER_DIR / "results/modal/table4_t4/ours/results/analysis/all_runs_long.csv",
}
SELECTED_LR = "3e-5"  # the SG lr of the primary test (chosen on seeds 0-9)
COLUMNS = {
    "eval_reward": "reward",
    "mean_squared_l2_error": "mse",
    "mean_estimator_gradient_norm": "estimator_norm",
    "target_gradient_norm": "target_norm",
    "mean_cosine_similarity": "cosine",
    "mean_sign_agreement": "sign_agreement",
}


def rel(p):
    p = Path(p).resolve()
    return p.relative_to(PAPER_DIR) if p.is_relative_to(PAPER_DIR) else p


# ------------------------------------------------------------------------------------------
# Stage 1: derive

def derive():
    from huggingface_hub import snapshot_download

    patterns = [f"modal/{s}/*/seed_*/sg_lr_*/evaluations.csv" for s in SWEEPS]
    root = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=patterns,
                                  local_dir=HUB_DIR))
    print(f"Downloaded {REPO} at revision {REVISION[:7]} ({', '.join(patterns)}) to {rel(root)}/")
    OUT.mkdir(parents=True, exist_ok=True)
    sha_lines = []
    for sweep in SWEEPS:
        files = sorted((root / "modal" / sweep).glob("*/seed_*/sg_lr_*/evaluations.csv"))
        same = differ = absent = 0
        rows = []
        for f in files:
            part = f.relative_to(root)                       # modal/<sweep>/<variant>/seed_<s>/sg_lr_<lr>/...
            sha_lines.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {part.as_posix()}")
            local = LOCAL_COPIES / part
            if not local.exists():
                absent += 1
            elif local.read_bytes() == f.read_bytes():
                same += 1
            else:
                differ += 1
                print(f"  DIFFERS from the local copy: {part}")
            variant, seed_dir, lr_dir = part.parts[2:5]
            seed, sg_lr = int(seed_dir.removeprefix("seed_")), lr_dir.removeprefix("sg_lr_")
            df = pd.read_csv(f)
            ov = df[df["scope"] == "overall"]
            want = {"backprop"} if variant == "backprop" else {"backprop", "sgprop"}
            for step in ALL_STEPS:
                at = ov[ov["step"] == step]
                if set(at["estimator"]) != want or len(at) != len(want):
                    raise SystemExit(f"{part}: step {step}: estimators {sorted(at['estimator'])}, want {sorted(want)}")
                for r in at.itertuples():
                    row = {"sweep": sweep, "variant": variant, "sg_lr": sg_lr, "seed": seed, "step": step,
                           "estimator": r.estimator, "validation_size": int(r.validation_size)}
                    row.update({new: float(getattr(r, old)) for old, new in COLUMNS.items()})
                    row["zero_mse"] = row["target_norm"] ** 2   # the always-zero estimator, exactly
                    rows.append(row)
        d = pd.DataFrame(rows).sort_values(["variant", "sg_lr", "seed", "step", "estimator"]).reset_index(drop=True)
        d = d[["sweep", "variant", "sg_lr", "seed", "step", "estimator", "validation_size", "reward", "mse",
               "zero_mse", "estimator_norm", "target_norm", "cosine", "sign_agreement"]]
        path = OUT / f"{sweep}_overall.csv"
        d.to_csv(path, index=False)
        n_runs = d.groupby(["variant", "sg_lr", "seed"]).ngroups
        print(f"{sweep}: {len(files)} files ({n_runs} runs), {len(d)} rows -> {rel(path)}; local copies: "
              f"{same} identical, {differ} differ, {absent} absent")
        if differ:
            raise SystemExit("a downloaded file differs from its local copy")
        check_against_committed(d, sweep)
    (OUT / "inputs_sha256.txt").write_text(
        f"# SHA-256 of the input files, dataset {REPO} at revision {REVISION}\n" + "\n".join(sha_lines) + "\n")
    print(f"SHA-256 of the {len(sha_lines)} input files -> {rel(OUT / 'inputs_sha256.txt')}")


def check_against_committed(d, sweep):
    """The run's own estimator (backprop for backprop runs, sgprop otherwise) must give the committed reward and
    MSE of the earlier analyses exactly."""
    ref = pd.read_csv(COMMITTED_ROWS[sweep], dtype={"sg_lr": str})
    own = d[(d.estimator == np.where(d.variant == "backprop", "backprop", "sgprop")) & d.step.isin(STEPS)]
    m = own.merge(ref, on=["variant", "sg_lr", "seed", "step"], how="inner", suffixes=("", "_ref"))
    n_ref = len(ref[ref.step.isin(STEPS)])
    dr = float((m.reward - m.reward_ref).abs().max())
    dm = float((m.mse - m.mse_ref).abs().max())
    print(f"  against {rel(COMMITTED_ROWS[sweep])}: {len(m)} of {n_ref} rows matched, largest difference "
          f"{dr:.1e} in reward, {dm:.1e} in MSE")
    if len(m) != n_ref or dr > 0 or dm > 0:
        raise SystemExit("derived rows do not match the committed rows")


# ------------------------------------------------------------------------------------------
# Stage 2: analyze (from the derived CSVs only)

def sem(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def t_ci(x, level=0.95):
    x = np.asarray(x, float)
    m = float(x.mean())
    h = float(stats.t.ppf(0.5 + level / 2, len(x) - 1)) * sem(x)
    return m, m - h, m + h


def runs(d, variant, sg_lr, estimator, step):
    x = d[(d.variant == variant) & (d.sg_lr == sg_lr) & (d.estimator == estimator) & (d.step == step)]
    return x.sort_values("seed").set_index("seed")


ROWS_40 = [  # (label, variant, SG lr, estimator)
    ("backprop runs, backprop estimator", "backprop", "none", "backprop"),
    (f"sg_same lr {SELECTED_LR} runs, sgprop estimator", "sg_same", SELECTED_LR, "sgprop"),
    (f"sg_same lr {SELECTED_LR} runs, backprop estimator", "sg_same", SELECTED_LR, "backprop"),
]
ROWS_T4 = [  # the rows of Table 4 (our headline SG lrs)
    ("backprop", "backprop", "none", "backprop"),
    ("sg_same lr 3e-5 (sgprop)", "sg_same", "3e-5", "sgprop"),
    ("sg_same lr 1e-5 (sgprop)", "sg_same", "1e-5", "sgprop"),
    ("sg_fresh5 lr 1e-5 (sgprop-5)", "sg_fresh5", "1e-5", "sgprop"),
    ("sg_fresh10 lr 1e-5 (sgprop-10)", "sg_fresh10", "1e-5", "sgprop"),
]


def describe(x):
    """Summary of one (run set, estimator, step): MSE and zero estimator x10^3, ratios, norms, agreement."""
    mse, zero = x.mse.to_numpy() * 1e3, x.zero_mse.to_numpy() * 1e3
    per_run = mse / zero
    return {
        "n": len(x),
        "mse": float(mse.mean()), "mse_sem": sem(mse),
        "zero": float(zero.mean()), "zero_sem": sem(zero),
        "mse_over_zero": float(mse.mean() / zero.mean()),
        "mse_over_zero_run_min": float(per_run.min()), "mse_over_zero_run_max": float(per_run.max()),
        "estimator_norm": float(x.estimator_norm.mean()), "target_norm": float(x.target_norm.mean()),
        "norm_ratio": float(x.estimator_norm.mean() / x.target_norm.mean()),
        # E||g - t||^2 >= (E||g - t||)^2 >= (E||g|| - ||t||)^2 > ||t||^2 when E||g|| > 2 ||t|| (Jensen, triangle)
        "runs_norm_above_2x_target": int((x.estimator_norm > 2 * x.target_norm).sum()),
        "runs_mse_above_zero": int((x.mse > x.zero_mse).sum()),
        "cosine": float(x.cosine.mean()), "cosine_sem": sem(x.cosine),
        "sign": float(x.sign_agreement.mean()), "sign_sem": sem(x.sign_agreement),
        "reward": float(x.reward.mean()),
    }


def f3(v):
    return f"{v:.3f}"


def digits(v):
    return 1 if abs(v) >= 10 else (2 if abs(v) >= 1 else 3)


def fmse(v):
    return f"{v:.{digits(v)}f}"


def fpm(m, s):
    """mean ± SEM, both with the mean's number of decimals"""
    return f"{m:.{digits(m)}f} ± {s:.{digits(m)}f}"


def interval(m, lo, hi, fmt="{:+.4f}"):
    return f"{fmt.format(m)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def analyze(out=OUT, src=OUT):
    seeds = pd.read_csv(Path(src) / "seeds_cpu2_overall.csv", dtype={"sg_lr": str})
    t4 = pd.read_csv(Path(src) / "table4_t4_overall.csv", dtype={"sg_lr": str})
    summary, md = [], []

    def keep(sweep, label, variant, sg_lr, estimator, step, s):
        summary.append({"sweep": sweep, "row": label, "variant": variant, "sg_lr": sg_lr, "estimator": estimator,
                        "step": step, **s})

    md.append("# What the gradient-MSE number measures: the always-zero estimator\n")
    md.append("Written by `scripts/mse_baseline.py` from `results/mse_baseline/seeds_cpu2_overall.csv` (40 seeds, CPU) "
              "and `results/mse_baseline/table4_t4_overall.csv` (Table 4 rerun, T4, 3 seeds); scope `overall` (the "
              f"five hidden layers). Post-hoc analysis. MSE and the zero estimator are x10^-3 (printed x10^3), mean ± "
              "SEM over seeds. Zero estimator = `target_gradient_norm**2`, the MSE of an estimator that always "
              "outputs 0. MSE / zero = ratio of the means (above 1: worse than always answering 0); the per-run "
              "range is in brackets. Norms: mean per-sample estimator norm and target norm, means over seeds.\n")

    # 1. Headline, step 1000, 40 seeds
    md.append("## 1. Step 1000, 40 seeds (seeds_cpu2)\n")
    md.append("| Runs, estimator | MSE | zero estimator | MSE / zero [per run] | estimator norm | target norm | "
              "norm ratio | cosine | sign agreement |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for label, v, lr, est in ROWS_40:
        for step in STEPS:
            s = describe(runs(seeds, v, lr, est, step))
            keep("seeds_cpu2", label, v, lr, est, step, s)
        s = describe(runs(seeds, v, lr, est, 1000))
        md.append(f"| {label} | {fpm(s['mse'], s['mse_sem'])} | {s['zero']:.3f} ± {s['zero_sem']:.3f} | "
                  f"{s['mse_over_zero']:.0f} [{s['mse_over_zero_run_min']:.0f}, {s['mse_over_zero_run_max']:.0f}] | "
                  f"{s['estimator_norm']:.4f} | {s['target_norm']:.4f} | {s['norm_ratio']:.1f} | "
                  f"{s['cosine']:+.4f} ± {s['cosine_sem']:.4f} | {s['sign']:.4f} ± {s['sign_sem']:.4f} |")
    bp = describe(runs(seeds, "backprop", "none", "backprop", 1000))
    sg = describe(runs(seeds, "sg_same", SELECTED_LR, "sgprop", 1000))
    md.append("")
    md.append(f"- Backprop / sgprop MSE (the paper's comparison): {bp['mse'] / sg['mse']:.1f}x. Zero estimator / "
              f"sgprop MSE: {sg['zero'] / sg['mse']:.3f} (zero of the sg_same runs); the zero estimator is "
              f"{sg['mse'] / sg['zero']:.0f}x below sgprop and {bp['mse'] / bp['zero']:.0f}x below backprop.")
    md.append(f"- Runs whose MSE is above the zero estimator's: backprop {bp['runs_mse_above_zero']} of {bp['n']}, "
              f"sgprop {sg['runs_mse_above_zero']} of {sg['n']}. Runs whose mean estimator norm is more than twice "
              f"the target norm (then MSE > ||t||^2 follows from the logged norms alone: E||g-t||^2 >= "
              f"(E||g|| - ||t||)^2): backprop {bp['runs_norm_above_2x_target']}, sgprop "
              f"{sg['runs_norm_above_2x_target']}.")
    md.append("- How much of the MSE is the size of the estimates: MSE = E||g||^2 - 2 E<g,t> + ||t||^2 and "
              "|E<g,t>| <= ||t|| E||g|| (Cauchy-Schwarz per sample), so the logged columns bound the second moment "
              "E||g||^2 to MSE - ||t||^2 ± 2 ||t|| E||g|| (x10^3, per run, then the mean over seeds):")
    for label, v, lr, est in ROWS_40:
        x = runs(seeds, v, lr, est, 1000)
        mid = (x.mse - x.zero_mse) * 1e3
        half = 2 * x.target_norm * x.estimator_norm * 1e3
        lo, hi = float((mid - half).mean()), float((mid + half).mean())
        keep("seeds_cpu2", label + ", E||g||^2 bounds", v, lr, est, 1000,
             {"n": len(x), "second_moment_lo": lo, "second_moment_hi": hi})
        md.append(f"  - {label}: E||g||^2 between {fmse(lo)} and {fmse(hi)}")
    md.append("")

    # 2. Steps 200-1000
    md.append("## 2. Steps 200-1000, 40 seeds: MSE / zero estimator\n")
    md.append("| Runs, estimator | " + " | ".join(f"Step {s}" for s in STEPS) + " |")
    md.append("|---|" + "---|" * len(STEPS))
    for label, v, lr, est in ROWS_40:
        cells = []
        for step in STEPS:
            s = describe(runs(seeds, v, lr, est, step))
            cells.append(f"{fmse(s['mse'])} / {s['zero']:.3f} = {s['mse_over_zero']:.0f}")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("")
    md.append("Cells: MSE / zero estimator = ratio (x10^-3, means over 40 seeds).\n")

    # 3. Scale-free agreement
    md.append("## 3. Scale-free agreement with the target, 40 seeds\n")
    md.append(f"Paired by run: inside an sg_same lr {SELECTED_LR} run both estimators are evaluated on the same 256 "
              "samples and the same target; difference sgprop minus backprop, mean and 95% t-interval over the 40 "
              "runs. Paired by seed: sgprop in the sg_same run minus backprop in the backprop run of the same seed "
              "(different policies and targets).\n")
    md.append("| Step | cosine, sgprop | cosine, backprop (same runs) | difference, paired by run | "
              "cosine, backprop runs | difference, paired by seed | sign, sgprop | sign, backprop (same runs) | "
              "sign difference, paired by run | sign, backprop runs | sign difference, paired by seed |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for step in STEPS:
        a = runs(seeds, "sg_same", SELECTED_LR, "sgprop", step)
        b = runs(seeds, "sg_same", SELECTED_LR, "backprop", step)
        c = runs(seeds, "backprop", "none", "backprop", step)
        assert list(a.index) == list(b.index) == list(c.index) == list(range(40))
        cells = []
        for col in ("cosine", "sign_agreement"):
            d_run = t_ci(a[col] - b[col])
            d_seed = t_ci(a[col] - c[col])
            for name, (m, lo, hi) in (("run", d_run), ("seed", d_seed)):
                summary.append({"sweep": "seeds_cpu2", "row": f"{col} difference sgprop - backprop, paired by {name}",
                                "variant": "sg_same", "sg_lr": SELECTED_LR, "estimator": "sgprop - backprop",
                                "step": step, "n": len(a), "diff": m, "diff_lo": lo, "diff_hi": hi})
            cells += [f"{a[col].mean():+.4f}" if col == "cosine" else f"{a[col].mean():.4f}",
                      f"{b[col].mean():+.4f}" if col == "cosine" else f"{b[col].mean():.4f}",
                      interval(*d_run), f"{c[col].mean():+.4f}" if col == "cosine" else f"{c[col].mean():.4f}",
                      interval(*d_seed)]
        md.append(f"| {step} | " + " | ".join(cells) + " |")
    md.append("")
    md.append("One-sample 95% t-intervals of the mean cosine at step 1000 (above 0: the estimates lean towards the "
              "target on average):\n")
    for label, v, lr, est in ROWS_40:
        x = runs(seeds, v, lr, est, 1000)
        md.append(f"- {label}: {interval(*t_ci(x.cosine))}")
    md.append("")

    # 4. Other SG lrs
    md.append("## 4. Other SG learning rates, step 1000, 40 seeds (sg_same runs)\n")
    md.append("| SG lr | reward | sgprop MSE | zero estimator | MSE / zero | norm ratio | cosine, sgprop | "
              "cosine, backprop (same runs) | cosine difference, paired by run | sign, sgprop |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for lr in ("1e-5", "3e-5", "1e-4", "3e-4", "1e-3"):
        x = runs(seeds, "sg_same", lr, "sgprop", 1000)
        y = runs(seeds, "sg_same", lr, "backprop", 1000)
        s = describe(x)
        for step in STEPS:
            if lr != SELECTED_LR:
                keep("seeds_cpu2", f"sg_same lr {lr} runs, sgprop estimator", "sg_same", lr, "sgprop", step,
                     describe(runs(seeds, "sg_same", lr, "sgprop", step)))
        md.append(f"| {lr} | {s['reward']:.3f} | {fmse(s['mse'])} | {s['zero']:.3f} | {s['mse_over_zero']:.0f} | "
                  f"{s['norm_ratio']:.1f} | {s['cosine']:+.4f} | {y.cosine.mean():+.4f} | "
                  f"{interval(*t_ci(x.cosine - y.cosine))} | {s['sign']:.4f} |")
    md.append("")

    # 5. Table 4 rerun
    md.append("## 5. Table 4 rerun (table4_t4, T4, seeds 0-2), step 1000\n")
    md.append("| Row | MSE | paper MSE | zero estimator | MSE / zero [per run] | norm ratio | cosine | sign agreement |")
    md.append("|---|---|---|---|---|---|---|---|")
    paper_1000 = {"backprop": PAPER["backprop"]["mse"][-1][0], "sg_same lr 3e-5 (sgprop)": PAPER["sgprop"]["mse"][-1][0],
                  "sg_fresh5 lr 1e-5 (sgprop-5)": 6.31, "sg_fresh10 lr 1e-5 (sgprop-10)": 5.37}
    for label, v, lr, est in ROWS_T4:
        for step in STEPS:
            keep("table4_t4", label, v, lr, est, step, describe(runs(t4, v, lr, est, step)))
        s = describe(runs(t4, v, lr, est, 1000))
        md.append(f"| {label} | {fpm(s['mse'], s['mse_sem'])} | {paper_1000.get(label, '')} | "
                  f"{s['zero']:.3f} ± {s['zero_sem']:.3f} | {s['mse_over_zero']:.0f} "
                  f"[{s['mse_over_zero_run_min']:.0f}, {s['mse_over_zero_run_max']:.0f}] | {s['norm_ratio']:.1f} | "
                  f"{s['cosine']:+.4f} | {s['sign']:.4f} |")
    md.append("")
    md.append("The paper does not report the target norm, so the zero estimator's value for the paper's own runs is "
              "not known.\n")

    # 6. What the logged columns cannot give
    md.append("## 6. What the logged columns cannot give\n")
    md.append("- The MSE after the best rescaling, min_c (1/N) sum_i ||c g_i - t||^2 = ||t||^2 - (E<g,t>)^2 / E||g||^2, "
              "needs E||g||^2 and E<g,t> over the samples. The runs log the mean norm E||g|| and the mean cosine "
              "E[<g,t> / (||g|| ||t||)], not these, so it cannot be computed from the files. With c = 0 allowed, it "
              "is at most ||t||^2 (the zero estimator) for every estimator.")
    md.append("- The sign agreement of the zero estimator (torch.sign(0) matches only entries where the target is "
              "exactly 0); the share of exact zeros is not logged.")
    md.append("- Per-sample values (spread of the norms, cosine against norm); only means over the 256 samples are "
              "logged.")
    md.append("")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md))
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False, float_format="%.6g")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", action="store_true", help="skip the download; use the committed derived CSVs")
    ap.add_argument("--out", default=str(OUT), help="where report.md and summary.csv go")
    a = ap.parse_args()
    if not a.analyze_only:
        derive()
    text = analyze(out=a.out)
    print()
    print(text)
    print(f"wrote {rel(Path(a.out) / 'report.md')} and {rel(Path(a.out) / 'summary.csv')}")


if __name__ == "__main__":
    main()
