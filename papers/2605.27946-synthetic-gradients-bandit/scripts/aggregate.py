"""Build the Table-4-style comparison from a mse-sweep directory.

Semantics copied from the author's summarize_sweep.py (commit fb5c6e6):
- reward: evaluations.csv eval_reward at the checkpoint step
- gradient MSE: mean_squared_l2_error at scope == "overall" (hidden-layers-only
  overall), in raw units; report x10^-3
- estimator: backprop rows for the backprop variant, sgprop rows for SG variants
- error: SEM (ddof=1) over the 3 seeds
- SG learning-rate selection for the headline table: reward-best across the
  five LRs on the same 3 seeds (post-hoc choice — flagged in the report)

Usage: python aggregate.py <sweep_dir>
"""
import json
import math
import os
import sys
from collections import defaultdict

import pandas as pd

CHECKPOINTS = [200, 400, 600, 800, 1000]
SEEDS = {0, 1, 2}


def sem(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


def collect(sweep_dir):
    rows = []
    manifests = []
    mf_path = os.path.join(sweep_dir, "manifest.jsonl")
    if os.path.exists(mf_path):
        with open(mf_path) as f:
            manifests = [json.loads(l) for l in f if l.strip()]
    if not manifests:
        sys.exit(f"no manifest.jsonl found under {sweep_dir}")
    for manifest in sorted(manifests, key=lambda m: (
            m.get("variant", ""), str(m.get("seed", "")),
            str(m.get("sg_lr", "")))):
        d = os.path.join(sweep_dir,
                         str(manifest.get("output_dir","")).strip("/"))
        variant = manifest.get("variant") or manifest.get("method") or "unknown"
        csv_path = os.path.join(d, "evaluations.csv")
        if not os.path.exists(csv_path):
            print(f"MISSING evaluations.csv: {d}", flush=True)
            continue
        sg_lr = manifest.get("sg_lr", manifest.get("gradient_lr", "na"))
        df = pd.read_csv(csv_path)
        cols = set(df.columns)
        for c in ("step", "eval_reward", "estimator", "scope", "mean_squared_l2_error"):
            if c not in cols:
                sys.exit(f"{csv_path}: missing column {c}; has {sorted(cols)}")
        est = "backprop" if "backprop" in str(variant) else "sgprop"
        for step in CHECKPOINTS:
            at = df[df["step"] == step]
            if at.empty:
                continue
            reward = float(at["eval_reward"].iloc[0])
            m = at[(at["scope"] == "overall") & (at["estimator"] == est)]
            if m.empty:
                hid = at[at["scope"].str.fullmatch(r"layer_\d+", na=False)
                         & (at["estimator"] == est)]
                if hid.empty:
                    print(f"NO MSE ROWS: {d} step {step}", flush=True)
                    continue
                mse = float(hid["mean_squared_l2_error"].sum())
            else:
                mse = float(m["mean_squared_l2_error"].iloc[0])
            rows.append(dict(variant=variant, sg_lr=sg_lr, seed=manifest.get("seed"),
                             step=step, reward=reward, mse=mse))
    return pd.DataFrame(rows)


def cell(df, variant, lr, step, col):
    xs = df[(df["variant"] == variant) & (df["sg_lr"].astype(str) == str(lr))
            & (df["step"] == step)][col].tolist()
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    return m, sem(xs)


def fmt(m, s):
    return "—" if m is None else f"{m:.3f}±{s:.3f}"


def fmt_mse(m, s):
    return "—" if m is None else f"{1000 * m:.1f}±{1000 * s:.1f}"


def main():
    sweep_dir = sys.argv[1]
    df = collect(sweep_dir)
    os.makedirs("results/analysis", exist_ok=True)
    df.to_csv("results/analysis/all_runs_long.csv", index=False)
    variants = sorted(df["variant"].unique())
    print("variants:", variants, "rows:", len(df))

    lrs = sorted({str(x) for x in df[df["variant"] != "backprop"]["sg_lr"]},
                 key=float)
    out = []
    # Headline table: reward-best LR per SG variant (paper-style, post-hoc)
    best = {}
    for v in [x for x in variants if x != "backprop"]:
        per_lr = []
        for lr in lrs:
            vals = [cell(df, v, lr, s, "reward")[0] for s in CHECKPOINTS]
            per_lr.append((sum(x for x in vals if x is not None) / max(
                sum(1 for x in vals if x is not None), 1), lr))
        per_lr.sort(reverse=True)
        best[v] = per_lr[0][1]
    for panel, col, fmtf in (("a_clean_eval_reward", "reward", fmt),
                             ("b_gradient_mse_x10^-3", "mse", fmt_mse)):
        out.append(f"\n### Panel {panel}\n")
        hdr = "| method | " + " | ".join(f"step {s}" for s in CHECKPOINTS) + " |"
        out.append(hdr)
        out.append("|" + "---|" * (len(CHECKPOINTS) + 1))
        for v in variants:
            lr = "none" if v == "backprop" else best[v]
            cells = []
            for s in CHECKPOINTS:
                m, sd = cell(df, v, lr, s, col)
                cells.append(fmtf(m, sd))
            tag = f" (lr={lr})" if v != "backprop" else ""
            out.append(f"| {v}{tag} | " + " | ".join(cells) + " |")
    # Appendix: every SG learning rate for every SG variant
    for v in [x for x in variants if x != "backprop"]:
        for lr in lrs:
            out.append(f"\n#### {v} lr={lr}\n")
            out.append("| step | reward | MSE x10^-3 |")
            out.append("|---|---|---|")
            for s in CHECKPOINTS:
                mr, sr = cell(df, v, lr, s, "reward")
                mm, sm = cell(df, v, lr, s, "mse")
                out.append(f"| {s} | {fmt(mr, sr)} | {fmt_mse(mm, sm)} |")
    # Comparison against the paper's Table 4 numbers
    paper = {"sg_same": {"reward": {600: 0.474, 1000: 0.602},
                         "mse": {1000: 21.0}},
             "backprop": {"reward": {600: 0.363, 1000: 0.521},
                          "mse": {1000: 380.0}}}
    out.append("\n### Claim check vs paper Table 4\n")
    for v in ("backprop", "sg_same"):
        lr = "none" if v == "backprop" else best.get(v, "?")
        for s in (600, 1000):
            m, sd = cell(df, v, lr, s, "reward")
            pm = paper[v]["reward"].get(s)
            out.append(f"- {v} step {s}: ours {fmt(m, sd)} vs paper "
                       f"{pm if pm else '—'}")
        mm, sm = cell(df, v, lr, 1000, "mse")
        out.append(f"- {v} step 1000 MSE x10^-3: ours {fmt_mse(mm, sm)} "
                   f"vs paper {paper[v]['mse'][1000]}")
    if "sg_same" in best:
        # Verdict arithmetic: sg_same must beat backprop beyond combined SEMs
        for s in (400, 600, 800, 1000):
            m1, s1 = cell(df, "sg_same", best["sg_same"], s, "reward")
            m0, s0 = cell(df, "backprop", "none", s, "reward")
            if None not in (m1, m0):
                gap = m1 - m0
                ok = gap > (s1 + s0)
                out.append(f"- step {s}: sg_same - backprop reward gap "
                           f"{gap:+.4f} (combined SEM {s1 + s0:.4f}) -> "
                           f"{'higher' if ok else 'NOT higher'}")
        m1, s1 = cell(df, "sg_same", best["sg_same"], 1000, "mse")
        m0, s0 = cell(df, "backprop", "none", 1000, "mse")
        if None not in (m1, m0):
            out.append(f"- step 1000 MSE ratio backprop/sg_same: "
                       f"{m0 / m1:.1f}x (paper claims ~18x)")
    text = "\n".join(out)
    with open("results/analysis/table4_comparison.md", "w") as f:
        f.write(text)
    print(text)
    print(f"\nBEST_LR(post-hoc, reward): {best}")
    print("NOTE: best-LR selection on the same 3 seeds is a post-hoc choice; "
          "all LRs reported in the appendix tables.")


if __name__ == "__main__":
    main()
