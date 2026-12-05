"""Training curve of a GRPO run: per-step reward statistics from rollouts.jsonl and the trainer's own log.

    python3 rl_env/train/curve.py RUN_DIR TRAIN_LOG --out rl_env/results/training_curve

RUN_DIR holds rollouts.jsonl (one line per rollout, written by the reward function: step, variant, reward, ...). Its
`step` is the trainer's global_step when the batch was generated, counted from 0; it is reported here as training
step step + 1, the count the trainer logs (checked: the mean reward of rollout step 0 equals the trainer's logged
reward for its first step).
TRAIN_LOG is the run's console log; the trainer prints one dict per optimizer step (logging_steps = 1) with
completions/clipped_ratio, completions/mean_length, loss, grad_norm and step_time, read here in order.
Writes OUT.json (one record per step) and OUT.png (panels on one step axis: mean reward, and the share of
completions cut off at the token limit; thin line per step, thick line the 10-step trailing mean). The PNG needs
matplotlib (env/requirements-plot.txt); without it only the JSON is written.

Added on 2026-12-05, after seeing the run up to step 74 (not part of the pre-registered plan; diagnostics only): the
trainer's logged policy entropy and frac_reward_zero_std, and two more panels, the share of groups (8 completions of
one variant) whose rewards are not all equal, from rollouts.jsonl, and the entropy. With beta = 0 a group without
reward spread has zero advantage and gives no gradient, so these show why the reward stops rising.
Added on 2026-12-06 (step 173), likewise a diagnostic: the steps whose logged gradient norm is exactly 0 (every group
of the step without reward spread), counted in OUT.json and printed per 10-step block. How far the adapter still
moves on such steps (AdamW's momentum) is measured from the checkpoints by train/adapter_drift.py.
"""

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path

WINDOW = 10
BLUE, ORANGE, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"


def trainer_log(path):
    text = Path(path).read_text(errors="replace")
    out = []
    for m in re.finditer(r"\{'loss'[^{}]*\}", text):
        d = ast.literal_eval(m.group(0))
        out.append({k: float(v) for k, v in d.items() if re.fullmatch(r"-?[0-9.e+-]+", str(v))})
    return out


def trailing(xs, w=WINDOW):
    return [sum(xs[max(0, i - w + 1):i + 1]) / len(xs[max(0, i - w + 1):i + 1]) for i in range(len(xs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("log")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    by_step = defaultdict(list)
    with open(Path(args.run) / "rollouts.jsonl") as f:
        for line in f:
            x = json.loads(line)
            by_step[x["step"]].append(x)
    logs = trainer_log(args.log)
    steps = sorted(by_step)
    recs = []
    for i, s in enumerate(steps):
        xs = by_step[s]
        groups = defaultdict(list)
        for x in xs:
            groups[x["variant"]].append(x["reward"])
        rec = dict(step=s + 1, rollouts=len(xs), mean_reward=sum(x["reward"] for x in xs) / len(xs),
                   share_at_1=sum(x["reward"] == 1.0 for x in xs) / len(xs),
                   share_with_program=sum(x["has_program"] for x in xs) / len(xs),
                   share_valid=sum(bool(x["valid"]) for x in xs) / len(xs),
                   learnable_share=sum(len(set(r)) > 1 for r in groups.values()) / len(groups))
        if i < len(logs):
            lg = logs[i]
            rec["trainer_reward"] = lg.get("reward")
            rec.update({k: lg.get(f) for k, f in (("cut_off", "completions/clipped_ratio"),
                                                   ("mean_length", "completions/mean_length"),
                                                   ("loss", "loss"), ("grad_norm", "grad_norm"),
                                                   ("step_time", "step_time"), ("entropy", "entropy"),
                                                   ("frac_reward_zero_std", "frac_reward_zero_std"))})
        recs.append(rec)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    zero = [r["step"] for r in recs if r.get("grad_norm") == 0.0]
    blocks = {f"{a}-{a + WINDOW - 1}": sum(a <= z < a + WINDOW for z in zero) for a in range(1, len(recs) + 1, WINDOW)}
    out.with_suffix(".json").write_text(json.dumps({"window": WINDOW, "zero_grad_steps": zero,
                                                    "zero_grad_per_block": blocks, "steps": recs}, indent=1) + "\n")
    print(f"steps with gradient norm exactly 0: {len(zero)} of {sum(r.get('grad_norm') is not None for r in recs)} "
          f"(first: step {zero[0] if zero else '-'}); per {WINDOW}-step block: "
          + ", ".join(f"{k}: {v}" for k, v in blocks.items()))
    n = len(recs)
    first, last = recs[:WINDOW], recs[-WINDOW:]
    mean = lambda rs, k: sum(r[k] for r in rs if r.get(k) is not None) / max(1, sum(r.get(k) is not None for r in rs))  # noqa: E731
    print(f"{n} steps; mean reward first {len(first)}: {mean(first, 'mean_reward'):.4f}, last {len(last)}: "
          f"{mean(last, 'mean_reward'):.4f}; cut off first: {mean(first, 'cut_off'):.3f}, last: {mean(last, 'cut_off'):.3f}; "
          f"groups with spread first: {mean(first, 'learnable_share'):.3f}, last: {mean(last, 'learnable_share'):.3f}; "
          f"entropy first: {mean(first, 'entropy'):.3f}, last: {mean(last, 'entropy'):.3f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True, dpi=150)
    xs = [r["step"] for r in recs]
    panels = [("mean_reward", "Mean reward of the 64 rollouts per step", BLUE, None),
              ("cut_off", "Share of completions cut off at 1,024 tokens", ORANGE, (0, 1.02)),
              ("learnable_share", "Share of the 8 groups per step whose rewards are not all equal "
               "(diagnostic, added after step 74)", BLUE, (0, 1.02)),
              ("entropy", "Mean token entropy of the policy (diagnostic, added after step 74)", ORANGE, None)]
    for ax, (key, title, color, ylim) in zip(axes, panels):
        pts = [(x, r[key]) for x, r in zip(xs, recs) if r.get(key) is not None]
        if not pts:
            continue
        px, py = zip(*pts)
        ax.plot(px, py, color=color, lw=1, alpha=0.35)
        tr = trailing(list(py))
        ax.plot(px, tr, color=color, lw=2)
        ax.annotate(f"{WINDOW}-step mean {tr[-1]:.3f}", (px[-1], tr[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(*(ylim or (0, max(0.05, max(py) * 1.1))))
        ax.margins(x=0.01)
    axes[-1].set_xlabel("training step")
    fig.text(0.01, 0.005, f"Qwen3-4B-Instruct-2507, GRPO with LoRA on the construction environment (L1). "
             f"Thin line: each step; thick line: trailing {WINDOW}-step mean.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 0.93, 1))
    fig.savefig(out.with_suffix(".png"))
    print(f"wrote {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
