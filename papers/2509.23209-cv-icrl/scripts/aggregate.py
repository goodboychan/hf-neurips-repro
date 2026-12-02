"""Aggregate the Table 11 intervention runs and apply the decision rule fixed in the README.

Input layout (one directory per task, written by run.sh stage "eval"):
    EVAL_ROOT/<ENV>/normal.json, zero.json, frozen.json      (+ .npz traces), --torch-seed 0
    EVAL_ROOT/<ENV>/normal_ts1.json, normal_ts2.json          evaluation-noise repeats
    EVAL_ROOT/<ENV>/frozen_final.json                         exploratory control (optional)
Output: OUT_DIR/summary.json and OUT_DIR/summary.md

Decision rule (README, "Decision rule"; fixed before any intervention run):
  Gate: the normal arm (torch seed 0) has AER >= 0.85 on both tasks and every one of the 20
  streams has at least one completed episode in every arm. Otherwise: inconclusive.
  For each task and intervention (zero, frozen): drop_i = AER_i(normal) - AER_i(intervention),
  paired by stream seed i = 0..19; mean drop with a two-sided 95% t interval (df 19);
  T = half the paper's drop for that cell.
    holds : interval lower bound > 0 and mean drop >= T
    fails : interval upper bound < T   (drop confidently smaller than half the paper's, or none)
    unclear otherwise
  Verdict for our checkpoint: verified if all four cells hold; falsified if any cell fails;
  inconclusive otherwise.
Usage: python scripts/aggregate.py EVAL_ROOT OUT_DIR [--train-root TRAIN_ROOT] [--data-root DATA_ROOT]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

TASKS = ["MiniGrid-SimpleCrossingS9N3-v0", "MiniGrid-BlockedUnlockPickup-v0"]
PAPER = {  # Table 11, AER mean +- population SD over 20 streams
    "MiniGrid-SimpleCrossingS9N3-v0": {"normal": (0.942, 0.020), "zero": (0.090, 0.152), "frozen": (0.286, 0.296)},
    "MiniGrid-BlockedUnlockPickup-v0": {"normal": (0.936, 0.027), "zero": (0.097, 0.124), "frozen": (0.241, 0.219)},
}
GATE_AER = 0.85
STREAMS = list(range(20))


def load(path):
    d = json.loads(Path(path).read_text())
    rows = sorted(d["per_stream"], key=lambda r: r["seed"])
    if [r["seed"] for r in rows] != STREAMS:
        raise ValueError(f"{path}: expected stream seeds 0..19")
    return d, rows


def arm_summary(d, rows):
    aer = np.array([np.nan if r["aer"] is None else r["aer"] for r in rows])
    ler = np.array([np.nan if r["ler"] is None else r["ler"] for r in rows])
    iff = np.array([np.nan if r["if"] is None else r["if"] for r in rows])
    eps = np.array([r["episodes"] for r in rows])
    def nanmean(x):  # nan (not an error) when no stream has a completed episode, e.g. in a smoke run
        return float(np.mean(x[~np.isnan(x)])) if (~np.isnan(x)).any() else float("nan")

    out = {
        "aer_mean": nanmean(aer), "aer_pop_sd": float(np.std(aer[~np.isnan(aer)])) if (~np.isnan(aer)).any()
        else float("nan"),
        "ler_mean": nanmean(ler), "if_percent_mean": 100 * nanmean(iff),
        "success_rate_mean": d["aggregate"]["success_rate_mean"],
        "episodes_mean": float(eps.mean()), "episodes_min": int(eps.min()),
        "streams_without_completed_episode": int((eps == 0).sum()),
        "checkpoint_sha256": d["checkpoint_sha256"], "torch_seed": d["args"]["torch_seed"],
        "num_steps": d["args"]["num_steps"], "per_stream_aer": aer.tolist(),
    }
    # the evaluator's own aggregate must agree with ours (it reports null when nothing completed)
    if d["aggregate"]["aer_mean"] is None:
        assert np.isnan(out["aer_mean"])
    else:
        assert abs(out["aer_mean"] - d["aggregate"]["aer_mean"]) < 1e-12
        assert abs(out["aer_pop_sd"] - d["aggregate"]["aer_std"]) < 1e-12
    return out


def paired(normal, other, threshold):
    drop = np.asarray(normal) - np.asarray(other)
    n = drop.size
    mean = float(drop.mean())
    sd = float(drop.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    lo, hi = mean - half, mean + half
    if lo > 0 and mean >= threshold:
        outcome = "holds"
    elif hi < threshold:
        outcome = "fails"
    else:
        outcome = "unclear"
    w = stats.wilcoxon(drop) if np.any(drop != 0) and not np.isnan(drop).any() else None
    return {"mean_drop": mean, "sd_drop": sd, "ci95": [lo, hi], "threshold_half_paper_drop": threshold,
            "streams_with_drop": int((drop > 0).sum()), "wilcoxon_p": None if w is None else float(w.pvalue),
            "outcome": outcome}


def token_checks(npz_path, condition, train_token_range):
    z = np.load(npz_path)
    raw, written = z["raw_predictions"].astype(np.float64), z["written_tokens"].astype(np.float64)
    steps, streams = raw.shape
    running_max = np.maximum(0.0, np.maximum.accumulate(raw, axis=0))  # m_-1 = 0, m_t = max(m_t-1, v_t)
    if condition == "normal":
        expected = running_max
    elif condition == "zero":
        expected = np.zeros_like(raw)
    elif condition.startswith("frozen"):
        expected = np.broadcast_to(written[0], raw.shape) if condition != "frozen" else \
            np.broadcast_to(np.maximum(0.0, raw[0]), raw.shape)
    else:
        raise ValueError(condition)
    rule_ok = bool(np.array_equal(written.astype(np.float32), np.asarray(expected, dtype=np.float32)))
    # last step at which the written token changes, per stream
    change = np.diff(written, axis=0) != 0
    last_change = [int(np.nonzero(change[:, j])[0].max() + 1) if change[:, j].any() else 0 for j in range(streams)]
    lo, hi = train_token_range
    above = written > hi
    first_above = [int(np.argmax(above[:, j])) for j in range(streams) if above[:, j].any()]
    return {
        "write_back_rule_exact": rule_ok,
        "raw_prediction": {"mean": float(raw.mean()), "min": float(raw.min()), "max": float(raw.max()),
                           "first_step_mean": float(raw[0].mean()),
                           "last_1000_steps_mean": float(raw[-1000:].mean())},
        "written_token": {"mean": float(written.mean()), "min": float(written.min()), "max": float(written.max()),
                          "final_mean": float(written[-1].mean()),
                          "distinct_values_per_stream_mean": float(np.mean([np.unique(written[:, j]).size
                                                                             for j in range(streams)])),
                          "last_change_step_median": float(np.median(last_change)),
                          "last_change_step_max": int(max(last_change)),
                          "fraction_of_steps_inside_training_token_range": float(
                              np.mean((written >= lo) & (written <= hi))),
                          "fraction_of_steps_above_training_token_max": float(above.mean()),
                          "streams_ever_above_training_token_max": len(first_above),
                          "first_step_above_training_token_max_median":
                              float(np.median(first_above)) if first_above else None},
        "running_max_of_raw_final_mean": float(running_max[-1].mean()),
        "first_write_back_value_mean": float(np.maximum(0.0, raw[0]).mean()),
        "first_write_back_value_range": [float(np.maximum(0.0, raw[0]).min()), float(np.maximum(0.0, raw[0]).max())],
    }


def nan_to_none(x):  # strict JSON: NaN (no completed episodes) becomes null
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [nan_to_none(v) for v in x]
    return None if isinstance(x, float) and np.isnan(x) else x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("eval_root"); p.add_argument("out_dir")
    p.add_argument("--data-root", help="dir with MiniGrid/<ENV>/val_last1000.pkl.json (training token range)")
    a = p.parse_args()
    root, out = Path(a.eval_root), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"tasks": {}, "gate": {}, "cells": {}}
    gate_ok = True
    for env in TASKS:
        t = {"arms": {}, "noise": {}, "paired": {}, "tokens": {}}
        token_range = (-np.inf, np.inf)
        if a.data_root:
            info = json.loads(Path(a.data_root, "MiniGrid", env, "val_last1000.pkl.json").read_text())
            s = info["summary_full_file"]
            token_range = (s["value_token_min"], s["value_token_max"])
            t["training_token_range"] = list(token_range)
        for arm in ["normal", "zero", "frozen", "normal_ts1", "normal_ts2", "frozen_final"]:
            f = root / env / f"{arm}.json"
            if not f.exists():
                continue
            d, rows = load(f)
            t["arms"][arm] = arm_summary(d, rows)
            npz = root / env / f"{arm}.npz"
            if npz.exists():
                cond = "normal" if arm.startswith("normal") else arm
                t["tokens"][arm] = token_checks(npz, cond, token_range)
        arms = t["arms"]
        shas = {v["checkpoint_sha256"] for v in arms.values()}
        t["same_checkpoint_all_arms"] = len(shas) == 1
        complete = all(arms[k]["streams_without_completed_episode"] == 0 for k in ("normal", "zero", "frozen"))
        task_gate = arms["normal"]["aer_mean"] >= GATE_AER and complete and t["same_checkpoint_all_arms"]
        summary["gate"][env] = {"normal_aer": arms["normal"]["aer_mean"], "all_streams_completed": complete,
                                "same_checkpoint": t["same_checkpoint_all_arms"], "passes": task_gate}
        gate_ok = gate_ok and task_gate
        normal = arms["normal"]["per_stream_aer"]
        for arm in ["zero", "frozen"]:
            paper_drop = PAPER[env]["normal"][0] - PAPER[env][arm][0]
            t["paired"][arm] = paired(normal, arms[arm]["per_stream_aer"], paper_drop / 2)
            summary["cells"][f"{env}:{arm}"] = t["paired"][arm]["outcome"]
        if "frozen_final" in arms:  # exploratory, not part of the verdict
            t["paired_exploratory_frozen_final"] = paired(normal, arms["frozen_final"]["per_stream_aer"], 0.0)
        reps = [arms[k]["aer_mean"] for k in ("normal", "normal_ts1", "normal_ts2") if k in arms]
        t["noise"] = {"normal_aer_by_torch_seed": reps, "range": float(max(reps) - min(reps))}
        summary["tasks"][env] = t
    cells = list(summary["cells"].values())
    if not gate_ok:
        verdict = "inconclusive (gate failed: normal arm not comparable to the paper)"
    elif all(c == "holds" for c in cells):
        verdict = "verified (for our checkpoint)"
    elif any(c == "fails" for c in cells):
        verdict = "falsified (for our checkpoint)"
    else:
        verdict = "inconclusive"
    summary["verdict_by_rule"] = verdict
    (out / "summary.json").write_text(json.dumps(nan_to_none(summary), indent=2) + "\n")

    lines = ["| Task | Arm | Paper AER | Ours AER (mean ± pop. SD) | Episodes/stream | Paired drop vs normal [95% CI] | Rule |",
             "|---|---|---|---|---|---|---|"]
    for env in TASKS:
        t = summary["tasks"][env]
        short = env.replace("MiniGrid-", "").replace("-v0", "")
        for arm in ["normal", "zero", "frozen", "normal_ts1", "normal_ts2", "frozen_final"]:
            if arm not in t["arms"]:
                continue
            s = t["arms"][arm]
            paper = PAPER[env].get(arm)
            paper_txt = f"{paper[0]:.3f} ± {paper[1]:.3f}" if paper else "–"
            pr = t["paired"].get(arm) or (t.get("paired_exploratory_frozen_final") if arm == "frozen_final" else None)
            drop_txt = f"{pr['mean_drop']:.3f} [{pr['ci95'][0]:.3f}, {pr['ci95'][1]:.3f}]" if pr else "–"
            rule = pr["outcome"] if arm in ("zero", "frozen") else ("exploratory" if arm == "frozen_final" else "–")
            lines.append(f"| {short} | {arm} | {paper_txt} | {s['aer_mean']:.3f} ± {s['aer_pop_sd']:.3f} | "
                         f"{s['episodes_mean']:.1f} | {drop_txt} | {rule} |")
    lines += ["", f"Gate: {json.dumps(nan_to_none(summary['gate']))}", "", f"Verdict by the fixed rule: **{verdict}**"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
