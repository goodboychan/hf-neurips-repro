"""Diagnostics aggregation for the entropy/seeds follow-up.

Phase A (entropy 0.0 = train.py default, seeds 0-2): backprop and sg_same at
SG lr {1e-5, 3e-5, 5e-3}, tables next to the paper's Table 4 values.
Phase B (entropy 0.01 = sweep settings, seeds 3-5): pooled with the completed
20261201-062920 sweep's seeds 0-2 (read-only downloads from the dataset) into
6-seed backprop vs sg_same comparisons at SG lr 1e-5 and 3e-5.

Metric semantics identical to aggregate.py / the author's summarize_sweep.py:
reward = eval_reward at the checkpoint step; MSE = mean_squared_l2_error at
scope "overall" (hidden-layers-only overall), estimator backprop rows for the
backprop variant and sgprop rows for SG variants; SEM (ddof=1) over seeds.

Usage: python diag_aggregate.py <diag_root>
"""
import json
import math
import os
import sys

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

CHECKPOINTS = [200, 400, 600, 800, 1000]
DS = "chans/sgprop-mnist-bandit-repro"
SWEEP = "ablations/mse/results/20261201-062920_mse_sweep"
PAPER = {
    "backprop": {"reward": {200: 0.186, 400: 0.252, 600: 0.363, 800: 0.438, 1000: 0.521},
                 "mse": {200: 196.0, 400: 222.0, 600: 290.0, 800: 335.0, 1000: 380.0}},
    "sg_same": {"reward": {200: 0.223, 400: 0.361, 600: 0.474, 800: 0.532, 1000: 0.602},
                "mse": {200: 11.5, 400: 13.6, 600: 17.2, 800: 17.4, 1000: 21.0}},
}


def sem(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)


def read_run(csv_path, variant):
    df = pd.read_csv(csv_path)
    est = "backprop" if variant == "backprop" else "sgprop"
    out = {}
    for s in CHECKPOINTS:
        at = df[df["step"] == s]
        if at.empty:
            continue
        r = float(at["eval_reward"].iloc[0])
        m = at[(at["scope"] == "overall") & (at["estimator"] == est)]
        if m.empty:
            hid = at[at["scope"].str.fullmatch(r"layer_\d+", na=False)
                     & (at["estimator"] == est)]
            mse = float(hid["mean_squared_l2_error"].sum())
        else:
            mse = float(m["mean_squared_l2_error"].iloc[0])
        out[s] = (r, mse)
    return out


def fmt(m, s):
    return "—" if m is None else f"{m:.3f}±{s:.3f}"


def fmt_mse(m, s):
    return "—" if m is None else f"{1000 * m:.1f}±{1000 * s:.1f}"


def main():
    root = sys.argv[1]
    with open(os.path.join(root, "manifest.jsonl")) as f:
        entries = [json.loads(l) for l in f if l.strip()]
    rows = []
    for e in entries:
        csv_path = os.path.join(root, e["output_dir"], "evaluations.csv")
        if not os.path.exists(csv_path):
            print(f"MISSING evaluations.csv: {e['output_dir']}", flush=True)
            continue
        vals = read_run(csv_path, e["variant"])
        for s, (r, m) in vals.items():
            rows.append(dict(phase=e["phase"], variant=e["variant"],
                             sg_lr=str(e["sg_lr"]), seed=e["seed"],
                             entropy=e["policy_entropy_coef"], step=s,
                             reward=r, mse=m))
    df = pd.DataFrame(rows)
    os.makedirs("analysis", exist_ok=True)
    df.to_csv("analysis/diag_runs_long.csv", index=False)
    out = []

    def cell(phase, variant, lr, seedset, step, col):
        sel = df[(df["phase"] == phase) & (df["variant"] == variant)
                 & (df["sg_lr"].astype(str) == str(lr))
                 & (df["seed"].isin(seedset)) & (df["step"] == step)]
        xs = sel[col].tolist()
        if not xs:
            return None, None
        return sum(xs) / len(xs), sem(xs)

    out.append("## Phase A — policy-entropy-coef 0.0 (train.py default), seeds 0-2\n")
    out.append("### Panel a: clean evaluation reward (mean ± SEM over 3 seeds)\n")
    hdr = "| method | " + " | ".join(f"step {s}" for s in CHECKPOINTS) + " |"
    out.append(hdr)
    out.append("|" + "---|" * (len(CHECKPOINTS) + 1))
    for variant, lr in [("backprop", "none"), ("sg_same", "1e-5"),
                        ("sg_same", "3e-5"), ("sg_same", "5e-3")]:
        cells = [fmt(*cell("A", variant, lr, {0, 1, 2}, s, "reward"))
                 for s in CHECKPOINTS]
        tag = f" (lr={lr})" if variant != "backprop" else ""
        out.append(f"| {variant}{tag} entropy 0.0 — ours | " + " | ".join(cells) + " |")
        key = "backprop" if variant == "backprop" else "sg_same"
        pcells = [f"{PAPER[key]['reward'][s]:.3f}" for s in CHECKPOINTS]
        out.append(f"| {variant.replace('sg_same', 'sgprop')}{tag} — paper Table 4 | "
                   + " | ".join(pcells) + " |")
    out.append("\n### Panel b: gradient MSE ×10⁻³ (mean ± SEM over 3 seeds)\n")
    out.append(hdr)
    out.append("|" + "---|" * (len(CHECKPOINTS) + 1))
    for variant, lr in [("backprop", "none"), ("sg_same", "1e-5"),
                        ("sg_same", "3e-5"), ("sg_same", "5e-3")]:
        cells = [fmt_mse(*cell("A", variant, lr, {0, 1, 2}, s, "mse"))
                 for s in CHECKPOINTS]
        tag = f" (lr={lr})" if variant != "backprop" else ""
        key = "backprop" if variant == "backprop" else "sg_same"
        pcells = [f"{PAPER[key]['mse'][s]:.2f}" for s in CHECKPOINTS]
        out.append(f"| {variant}{tag} entropy 0.0 — ours | " + " | ".join(cells) + " |")
        out.append(f"| {variant.replace('sg_same', 'sgprop')}{tag} — paper Table 4 | "
                   + " | ".join(pcells) + " |")

    out.append("\n## Phase B — policy-entropy-coef 0.01 (sweep settings), pooled seeds 0-5\n")
    out.append("Seeds 0-2 come from the completed 20261201-062920 sweep "
               "(read-only); seeds 3-5 from phase B runs.\n")
    for variant, lr in [("backprop", "none"), ("sg_same", "1e-5"), ("sg_same", "3e-5")]:
        got = 0
        for seed in (0, 1, 2):
            rel = f"{SWEEP}/{'backprop' if variant == 'backprop' else 'sg_same'}/seed_{seed}/sg_lr_{lr}/evaluations.csv"
            try:
                p = hf_hub_download(repo_id=DS, filename=rel, repo_type="dataset")
            except Exception as e:
                print(f"pool download failed: {rel}: {e!r}", flush=True)
                continue
            vals = read_run(p, variant)
            for s, (r, m) in vals.items():
                rows.append(dict(phase="B", variant=variant, sg_lr=lr, seed=seed,
                                 entropy=0.01, step=s, reward=r, mse=m))
                got += 1
        print(f"pooled {got} checkpoint-rows for {variant} lr={lr} seeds 0-2", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("analysis/diag_runs_long.csv", index=False)
    seeds6 = {0, 1, 2, 3, 4, 5}
    for variant, lr in [("backprop", "none"), ("sg_same", "1e-5"), ("sg_same", "3e-5")]:
        out.append(f"\n### {variant}" + (f" (lr={lr})" if variant != "backprop" else "") +
                   f" — 6 seeds (0-5), entropy 0.01\n")
        out.append("| step | reward | MSE ×10⁻³ |")
        out.append("|---|---|---|")
        for s in CHECKPOINTS:
            mr, sr = cell("B", variant, lr, seeds6, s, "reward")
            mm, sm = cell("B", variant, lr, seeds6, s, "mse")
            out.append(f"| {s} | {fmt(mr, sr)} | {fmt_mse(mm, sm)} |")
    out.append("\n### Pooled gap check: sg_same − backprop (6 seeds, entropy 0.01)\n")
    for lr in ("1e-5", "3e-5"):
        for s in CHECKPOINTS:
            m1, s1 = cell("B", "sg_same", lr, seeds6, s, "reward")
            m0, s0 = cell("B", "backprop", "none", seeds6, s, "reward")
            if None in (m1, m0):
                continue
            gap = m1 - m0
            out.append(f"- lr {lr} step {s}: gap {gap:+.4f} "
                       f"(combined SEM {s1 + s0:.4f}) -> "
                       f"{'higher' if gap > (s1 + s0) else ('lower' if gap < 0 else 'NOT higher')}")
    text = "\n".join(out)
    with open("analysis/diag_report.md", "w") as f:
        f.write(text)
    print(text, flush=True)

    # push the analysis to the dataset (new path)
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.upload_folder(folder_path="analysis", repo_id=DS, repo_type="dataset",
                      path_in_repo="ablations/mse/analysis_diag",
                      commit_message="follow-up diagnostics: entropy 0.0 vs 0.01, seeds 3-5")
    print("uploaded analysis to ablations/mse/analysis_diag", flush=True)


if __name__ == "__main__":
    main()
