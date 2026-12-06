"""Compare base and trained models on the held-out variants (the pre-registered analysis, README step 4).

    python3 rl_env/train/evaluate.py BASE.jsonl[.gz] TRAINED.jsonl[.gz] --out rl_env/results/heldout_L1

Inputs: the per-completion files of train/sample.py (same variants, level and protocol for both models: 8 samples at
temperature 1.0 plus one greedy sample per variant).

Primary metric: mean reward = per-variant mean over the 8 samples, averaged over variants, with a percentile
bootstrap 95% CI over variants (10,000 resamples, seed 0). Also the share of samples at reward 1.0, with its CI.
Improvement: the paired bootstrap 95% CI of (trained - base) mean reward, resampling variants, lies above 0.
Descriptive: greedy mean reward; breakdowns by algorithm, normalization, next features and aux; the share of
completions cut off at the token limit, and the mean reward among completions that finished (separates "answers
within the budget" from "answers correctly"); the paper's two variants.
Writes OUT.json and OUT.md.
"""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RL_ENV = Path(__file__).resolve().parents[1]
B, SEED = 10_000, 0


def load(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def specs():
    return {r["id"]: r["spec"] for r in map(json.loads, (RL_ENV / "variants" / "variants.jsonl").open())}


def per_variant(lines, key=lambda x: x["reward"]):
    by = defaultdict(list)
    for x in lines:
        if not x["greedy"]:
            by[x["variant"]].append(key(x))
    return {v: float(np.mean(r)) for v, r in by.items()}


def boot_ci(values, rng):
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(B, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(lines, ids, rng):
    mean_r = per_variant(lines)
    full = per_variant(lines, lambda x: float(x["reward"] == 1.0))
    cut = per_variant(lines, lambda x: float(x["finish"] == "length"))
    finished = [x["reward"] for x in lines if not x["greedy"] and x["finish"] != "length"]
    greedy = {x["variant"]: x["reward"] for x in lines if x["greedy"]}
    return {
        "variants": len(ids),
        "mean_reward": boot_ci([mean_r[v] for v in ids], rng),
        "share_at_1": boot_ci([full[v] for v in ids], rng),
        "share_cut_off": float(np.mean([cut[v] for v in ids])),
        "mean_reward_finished": float(np.mean(finished)) if finished else None,
        "finished_completions": len(finished),
        "greedy_mean_reward": float(np.mean([greedy[v] for v in ids])) if greedy else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("trained")
    ap.add_argument("--out", required=True)
    ap.add_argument("--level", default=None, help="keep only this instruction level")
    args = ap.parse_args()
    base, trained = load(args.base), load(args.trained)
    if args.level:
        base = [x for x in base if x["level"] == args.level]
        trained = [x for x in trained if x["level"] == args.level]
    assert len({x["level"] for x in base + trained}) == 1, "one instruction level at a time (--level)"
    sp = specs()
    ids = sorted(set(per_variant(base)) & set(per_variant(trained)))
    assert set(ids) == set(per_variant(base)) == set(per_variant(trained)), "the two files cover different variants"
    rng = np.random.default_rng(SEED)
    result = {"base": summarize(base, ids, rng), "trained": summarize(trained, ids, rng)}
    b, t = per_variant(base), per_variant(trained)
    diff = [t[v] - b[v] for v in ids]
    result["difference"] = boot_ci(diff, rng)
    result["improvement"] = result["difference"][1] > 0
    groups = {
        "algorithm": lambda s: s["algorithm"],
        "normalization": lambda s: s["normalization"],
        "next_features": lambda s: s["next_features"],
        "aux": lambda s: any(blk["name"] == "aux" for blk in s["blocks"]),
        "paper variant": None,
    }
    result["breakdown"] = {}
    for name, fn in groups.items():
        cats = defaultdict(list)
        for v in ids:
            key = (v if v.startswith("paper-") else None) if fn is None else str(fn(sp[v]))
            if key is not None:
                cats[key].append(v)
        result["breakdown"][name] = {k: {"variants": len(vs), "base": float(np.mean([b[v] for v in vs])),
                                         "trained": float(np.mean([t[v] for v in vs]))} for k, vs in cats.items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    f = lambda c: f"{c[0]:.4f} [{c[1]:.4f}, {c[2]:.4f}]"  # noqa: E731
    # wording of the header from the data (fixed 2026-12-06: it said "held-out ... plus one greedy sample" for every
    # file; the numbers are unchanged)
    split = {x.get("split") for x in base + trained}
    kind = "Held-out" if split == {"heldout"} else "Training (calibration)" if split == {"train"} else "Mixed"
    greedy = " plus one greedy sample" if any(x["greedy"] for x in base + trained) else ""
    md = [f"{kind} variants: {len(ids)}, level {base[0]['level']}; 8 samples per variant at temperature 1.0{greedy}; "
          f"95% percentile bootstrap CIs over variants ({B:,} resamples).", "",
          "| | base | trained |", "|---|---|---|",
          f"| mean reward | {f(result['base']['mean_reward'])} | {f(result['trained']['mean_reward'])} |",
          f"| share of samples at 1.0 | {f(result['base']['share_at_1'])} | {f(result['trained']['share_at_1'])} |",
          "| greedy mean reward | " + " | ".join("–" if r["greedy_mean_reward"] is None else
                                                 f"{r['greedy_mean_reward']:.4f}"
                                                 for r in (result["base"], result["trained"])) + " |",
          f"| share cut off at the token limit | {result['base']['share_cut_off']:.3f} | "
          f"{result['trained']['share_cut_off']:.3f} |",
          f"| mean reward of finished completions (n) | "
          + " | ".join(f"{r['mean_reward_finished']:.4f} ({r['finished_completions']})"
                       if r["mean_reward_finished"] is not None else "– (0)"
                       for r in (result["base"], result["trained"])) + " |", "",
          f"Paired difference (trained − base) in mean reward: {f(result['difference'])}. "
          f"Improvement by the pre-registered rule (CI above 0): **{'yes' if result['improvement'] else 'no'}**.",
          "", "| breakdown | group | variants | base | trained |", "|---|---|---|---|---|"]
    for name, cats in result["breakdown"].items():
        for k, c in sorted(cats.items()):
            md.append(f"| {name} | {k} | {c['variants']} | {c['base']:.4f} | {c['trained']:.4f} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    sys.exit(main())
