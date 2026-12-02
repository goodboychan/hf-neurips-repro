"""Tables, falsification rule and Figure 4-style plot for the 2603.20103 reproduction.

Reads the training logs (logs/train/*.log; the last `RUN_DIR=... STATUS=ok` block of each log names the
run's checkpoint folder), the authors' evaluation files next to the checkpoints
(test_evaluations__model_top_1.npz and test_evaluations__last_<steps>.npz, 50 episodes each, written by
`main.py mode=evaluate`) and the validation history (evaluations.npz, 20 episodes every 10k steps).

Interval rules (per setting, over the per-seed mean returns):
  authors: mean +- 1.96 * std(ddof=0) / sqrt(n)   (get_evaluation_stats in visualize_utils_FBRL.py)
  t:       mean +- t(0.975, n-1) * std(ddof=1) / sqrt(n)

Usage: python scripts/analyze.py --author-dir external/spectral_alignment --log-dir logs/train --out results
"""

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
GAP_MIN = 0.3  # falsification rule: k = 10 must beat k = 1 by at least this much

# (group, label, k, gamma, d); paper values are read off Figure 4 (claim card), so approximate
SETTINGS = [
    ("A", "k=10, gamma 0.95, d 100", 10, "0.95", 100),
    ("A", "k=1, gamma 0.95, d 100", 1, "0.95", 100),
    ("B", "k=1, gamma 0.95, d 25", 1, "0.95", 25),
    ("B", "k=1, gamma 0.95, d 400", 1, "0.95", 400),
    ("C", "k=1, gamma 0.9, d 100", 1, "0.9", 100),
    ("C", "k=1, gamma 0.99, d 100", 1, "0.99", 100),
    ("C", "k=1, gamma 0.999, d 100", 1, "0.999", 100),
]
PAPER = {(10, "0.95", 100): "~0.87", (1, "0.95", 100): "~0.20"}
PAPER_K1_MAX = 0.21  # "no k = 1 setting gets above about 0.21"


def parse_logs(log_dir):
    """(k, gamma, d, seed) -> dict(run_dir, attempts, failed)."""
    runs = {}
    for f in sorted(Path(log_dir).glob("*.log")):
        key, attempts, failed, run_dir = None, 0, 0, None
        for line in f.read_text(errors="replace").splitlines():
            m = re.search(r"\bRUN k=(\d+) gamma=([\d.]+) d=(\d+) seed=(\d+)", line)
            if m:
                key = (int(m[1]), m[2], int(m[3]), int(m[4]))
                attempts += 1
            m = re.search(r"RUN_DIR=(\S+) STATUS=(\w+)", line)
            if m:
                if m[2] == "ok":
                    run_dir = m[1]
                else:
                    failed += 1
        if key is not None:
            runs[key] = {"run_dir": run_dir, "attempts": attempts, "failed": failed, "log": f.name}
    return runs


def load_run(author_dir, run_dir, steps):
    d = Path(author_dir) / run_dir
    out = {}
    for name, fn in [("top1", "test_evaluations__model_top_1.npz"), ("last", f"test_evaluations__last_{steps}.npz")]:
        p = d / fn
        out[name] = float(np.mean(np.load(p)["returns"])) if p.exists() else None
    p = d / "evaluations.npz"
    if p.exists():
        ev = np.load(p, allow_pickle=True)
        t = np.asarray(ev["timesteps"])
        v = np.array([np.mean(r) for r in ev["returns"]])
        # base.py keeps model_top_1 as the latest checkpoint whose validation mean is >= the best so far
        best = int(np.flatnonzero(v == v.max())[-1])
        out.update(val_steps=t, val_means=v, sel_step=int(t[best]), sel_val=float(v[best]),
                   val_last10=float(np.mean(v[-10:])))
    return out


def stats(x):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    n = len(x)
    if n == 0:
        return dict(n=0, mean=math.nan, ci_auth=math.nan, ci_t=math.nan)
    ci_auth = 1.96 * np.std(x) / math.sqrt(n)
    ci_t = T975[n - 1] * np.std(x, ddof=1) / math.sqrt(n) if n >= 2 else math.nan
    return dict(n=n, mean=float(np.mean(x)), ci_auth=float(ci_auth), ci_t=float(ci_t))


def overlap(a, b, key):
    return (a["mean"] - a[key]) <= (b["mean"] + b[key]) and (b["mean"] - b[key]) <= (a["mean"] + a[key])


def apply_rule(summ, ckpt, key):
    """Falsification rule (written in the README before the runs). Returns text lines and a verdict."""
    k10 = summ.get(("A", 10, "0.95", 100, ckpt))
    k1 = summ.get(("A", 1, "0.95", 100, ckpt))
    lines = []
    if not k10 or not k1 or k10["n"] < 2 or k1["n"] < 2:
        return ["group A incomplete"], "pending"
    gap = k10["mean"] - k1["mean"]
    ov = overlap(k10, k1, key)
    r1 = gap >= GAP_MIN and not ov
    lines.append(f"Rule 1 (group A): gap k10 - k1 = {gap:.3f} (needs >= {GAP_MIN}); intervals "
                 f"{'overlap' if ov else 'do not overlap'} -> {'passes' if r1 else 'FAILS'}")
    comparable = []
    checked = 0
    for g, label, k, gm, d in SETTINGS:
        if k != 1:
            continue
        s = summ.get((g, k, gm, d, ckpt))
        if not s or s["n"] < 2:
            continue
        checked += 1
        c = overlap(s, k10, key) or (k10["mean"] - s["mean"]) < GAP_MIN
        if c:
            comparable.append(label)
    lines.append(f"Rule 2 (k = 1 settings checked: {checked} of 5): "
                 + (f"comparable to k = 10: {', '.join(comparable)}" if comparable else "none comparable to k = 10"))
    if not r1 or comparable:
        verdict = "falsified"
    elif checked < 5:
        verdict = "consistent so far (groups B/C incomplete)"
    else:
        verdict = "verified"
    lines.append(f"Outcome: {verdict}")
    return lines, verdict


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author-dir", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1_000_000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = parse_logs(args.log_dir)
    per_seed, summ, curves = [], {}, {}
    for g, label, k, gm, d in SETTINGS:
        vals = {"top1": [], "last": [], "val_last10": []}
        curves[(k, gm, d)] = []
        for seed in range(5):
            r = runs.get((k, gm, d, seed))
            if not r or not r["run_dir"]:
                continue
            data = load_run(args.author_dir, r["run_dir"], args.steps)
            row = dict(group=g, k=k, gamma=gm, d=d, seed=seed, run_dir=r["run_dir"], attempts=r["attempts"],
                       failed_attempts=r["failed"], return_top1=data.get("top1"), return_last=data.get("last"),
                       selected_step=data.get("sel_step"), selected_val_return=data.get("sel_val"),
                       val_mean_last10=data.get("val_last10"))
            per_seed.append(row)
            for c in vals:
                vals[c].append(row["return_top1" if c == "top1" else "return_last" if c == "last" else "val_mean_last10"])
            if "val_means" in data:
                curves[(k, gm, d)].append((data["val_steps"], data["val_means"]))
        for c in vals:
            summ[(g, k, gm, d, c)] = stats(vals[c])

    with open(out / "per_seed.csv", "w", newline="") as f:
        if per_seed:
            w = csv.DictWriter(f, fieldnames=list(per_seed[0].keys()))
            w.writeheader()
            w.writerows(per_seed)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "k", "gamma", "d", "checkpoint", "n_seeds", "mean", "ci95_authors", "ci95_t", "paper"])
        for g, label, k, gm, d in SETTINGS:
            for c in ("top1", "last", "val_last10"):
                s = summ[(g, k, gm, d, c)]
                paper = PAPER.get((k, gm, d), f"<= ~{PAPER_K1_MAX}" if k == 1 else "")
                w.writerow([g, k, gm, d, c, s["n"], fmt(s["mean"], 4), fmt(s["ci_auth"], 4), fmt(s["ci_t"], 4),
                            paper if c == "top1" else ""])

    md = ["# Results (generated by scripts/analyze.py)", ""]
    md += ["Mean return = success rate over 50 test episodes per seed, averaged over seeds. Intervals are 95%:",
           "*authors* = 1.96 * std(ddof=0) / sqrt(n) as in the authors' plotting code; *t* = Student t, ddof=1.", ""]
    for c, title in [("top1", "`model_top_1.zip` (best validation checkpoint; what the paper plots)"),
                     ("last", f"`last_{args.steps}.zip` (final checkpoint; selection check)")]:
        md += [f"## {title}", "",
               "| Group | Setting | Paper | Ours (mean) | 95% CI, authors | 95% CI, t | Seeds | Per-seed |",
               "|---|---|---|---|---|---|---|---|"]
        for g, label, k, gm, d in SETTINGS:
            s = summ[(g, k, gm, d, c)]
            seeds = [r for r in per_seed if (r["k"], r["gamma"], r["d"]) == (k, gm, d)]
            col = "return_top1" if c == "top1" else "return_last"
            per = ", ".join(fmt(r[col], 2) for r in seeds)
            paper = PAPER.get((k, gm, d), f"<= ~{PAPER_K1_MAX}" if k == 1 else "")
            ci_a = f"[{fmt(s['mean'] - s['ci_auth'])}, {fmt(s['mean'] + s['ci_auth'])}]" if s["n"] else "n/a"
            ci_t = f"[{fmt(s['mean'] - s['ci_t'])}, {fmt(s['mean'] + s['ci_t'])}]" if s["n"] >= 2 else "n/a"
            md.append(f"| {g} | {label} | {paper} | {fmt(s['mean'])} | {ci_a} | {ci_t} | {s['n']} | {per} |")
        md.append("")
        for key, name in [("ci_auth", "authors' interval"), ("ci_t", "t-interval")]:
            lines, _ = apply_rule(summ, c, key)
            md += [f"Falsification rule with the {name}:", ""] + [f"- {l}" for l in lines] + [""]
    md += ["## Checkpoint selection", "",
           "| Setting | Seed | Selected step | Its validation return (20 ep.) | Test, top_1 (50 ep.) | Test, last (50 ep.) | Validation mean, last 10 |",
           "|---|---|---|---|---|---|---|"]
    for r in per_seed:
        md.append(f"| k={r['k']}, gamma {r['gamma']}, d {r['d']} | {r['seed']} | {r['selected_step']} | "
                  f"{fmt(r['selected_val_return'], 2)} | {fmt(r['return_top1'], 2)} | {fmt(r['return_last'], 2)} | "
                  f"{fmt(r['val_mean_last10'], 2)} |")
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    plot(summ, per_seed, curves, out)


def plot(summ, per_seed, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {1: "#257de0", 10: "#f47230"}  # categorical slots 1 and 2 of the reference palette
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})

    panels = [
        ("(a) action repeat k  (gamma 0.95, d 100)", "Temporal abstraction (k)",
         [("1", ("A", 1, "0.95", 100)), ("10", ("A", 10, "0.95", 100))]),
        ("(b) embedding dimension at k = 1  (gamma 0.95)", "Embedding dimension (d)",
         [("25", ("B", 1, "0.95", 25)), ("100", ("A", 1, "0.95", 100)), ("400", ("B", 1, "0.95", 400)),
          ("k=10\nd 100", ("A", 10, "0.95", 100))]),
        ("(c) discount at k = 1  (d 100)", "Discount factor (gamma)",
         [("0.9", ("C", 1, "0.9", 100)), ("0.95", ("A", 1, "0.95", 100)), ("0.99", ("C", 1, "0.99", 100)),
          ("0.999", ("C", 1, "0.999", 100)), ("k=10\n0.95", ("A", 10, "0.95", 100))]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2, 4, 5]}, sharey=True)
    for ax, (title, xlabel, bars) in zip(axes, panels):
        for i, (lab, (g, k, gm, d)) in enumerate(bars):
            s = summ[(g, k, gm, d, "top1")]
            if s["n"] == 0:
                ax.text(i, 0.03, "not run", ha="center", color=INK2, fontsize=8)
                continue
            ax.bar(i, s["mean"], width=0.62, color=COL[k], alpha=0.85, edgecolor="white", linewidth=2, zorder=2)
            if s["n"] >= 2:
                ax.errorbar(i, s["mean"], yerr=s["ci_auth"], color=INK, capsize=5, lw=1.4, zorder=4)
            pts = [r["return_top1"] for r in per_seed if (r["k"], r["gamma"], r["d"]) == (k, gm, d)
                   and r["return_top1"] is not None]
            xs = i + np.linspace(-0.15, 0.15, len(pts)) if len(pts) > 1 else [i]
            ax.scatter(xs, pts, s=16, color="white", edgecolor=INK, linewidth=0.8, zorder=5)
            ax.text(i, min(s["mean"] + (s["ci_auth"] if s["n"] >= 2 else 0) + 0.03, 1.02), f"{s['mean']:.2f}",
                    ha="center", va="bottom", fontsize=9, color=INK)
            paper = {(10, "0.95", 100): 0.87, (1, "0.95", 100): 0.20}.get((k, gm, d))
            if paper is not None:
                ax.plot([i - 0.36, i + 0.36], [paper, paper], color=INK, lw=2, ls=(0, (2, 1.5)), zorder=6)
        if len(bars) > 2:  # paper: no k = 1 setting above ~0.21
            n1 = len(bars) - 1
            ax.plot([-0.45, n1 - 0.55], [PAPER_K1_MAX, PAPER_K1_MAX], color=INK2, lw=1, ls=":", zorder=1)
            ax.text(n1 - 0.55, PAPER_K1_MAX + 0.015, "paper: k=1 <= ~0.21", ha="right", fontsize=8, color=INK2)
        ax.set_xticks(range(len(bars)), [b[0] for b in bars])
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Mean return (success rate)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Patch(color=COL[1], alpha=0.85, label="k = 1 (ours)"), Patch(color=COL[10], alpha=0.85, label="k = 10 (ours)"),
               Line2D([], [], color=INK, lw=2, ls=(0, (2, 1.5)), label="paper (read off Fig. 4)"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, label="per seed")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.04, "Bars: mean over seeds of the 50-episode test return of model_top_1.zip; "
             "error bars: authors' 95% interval (1.96 * std / sqrt(n)).", ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "figure4_reproduction.png", dpi=150, bbox_inches="tight")
    fig.savefig(out / "figure4_reproduction.pdf", bbox_inches="tight")
    plt.close(fig)

    # validation curves (20 episodes every 10k steps), mean over seeds
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    order = [((10, "0.95", 100), "k=10, gamma 0.95, d 100"), ((1, "0.95", 100), "k=1, gamma 0.95, d 100"),
             ((1, "0.95", 25), "k=1, d 25"), ((1, "0.95", 400), "k=1, d 400"), ((1, "0.9", 100), "k=1, gamma 0.9"),
             ((1, "0.99", 100), "k=1, gamma 0.99"), ((1, "0.999", 100), "k=1, gamma 0.999")]
    k1_cols = ["#257de0", "#00b894", "#6a4ce2", "#ee7fac", "#008a17", "#f2a600"]
    ci = 0
    for key, lab in order:
        cs = curves.get(key) or []
        if not cs:
            continue
        n = min(len(c[1]) for c in cs)
        m = np.mean([c[1][:n] for c in cs], axis=0)
        col = COL[10] if key[0] == 10 else k1_cols[ci]
        ci += key[0] == 1
        ax.plot(cs[0][0][:n], m, color=col, lw=2 if key[0] == 10 else 1.4, label=f"{lab} ({len(cs)} seeds)")
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Validation return (20 episodes)")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "validation_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
