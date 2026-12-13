#!/usr/bin/env python3
"""Write a machine-readable results.json for each of the five submitted papers.

    python3 scripts/make_results_json.py           # writes papers/<folder>/results.json
    python3 scripts/make_results_json.py --check   # rebuilds in memory and compares with the files

Standard library only. The submission form recommends a results.json with the paper's value and ours for each
claim ("reported", "measured", "tolerance", "entrypoint", "hardware", "runtime_min"); each paper's staging script
copies the file to the root of its Space.

Every number is read from a result file committed in this repository (listed in "sources"). The paper's own
values come from the same places as on the overview page: result tables for 2605.05755, 2509.23209 and 2603.20103,
and the claim's sentence in the README for 2605.25267 and 2605.27946. The verdicts come from overview/data.json,
and the aggregate numbers are checked against overview/build_overview.py, so this file, the overview and the
paper pages cannot disagree. The text fields (entrypoint, hardware, run time) restate each paper README.
"""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "overview"))
import build_overview as bo  # noqa: E402  (its main() runs only as a script)

ORG_PAPERS = "https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers"
SCHEMA_NOTE = ("One entry per compared number. reported: the paper's value (rounded to 6 decimals, which only "
               "drops floating-point noise from differences of the paper's numbers); measured: ours. Intervals "
               "are [low, high]. Fields that do not apply to a paper are left out.")


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def rows(rel):
    with open(ROOT / rel, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rule_from_readme(folder):
    m = re.search(r"^- \*\*The claim is falsified if\*\*: (.+)$", read(f"{folder}/README.md"), re.M)
    if not m:
        sys.exit(f"make_results_json: no falsification rule in {folder}/README.md")
    return m.group(1).strip()


def close(a, b, what):
    if not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12):
        sys.exit(f"make_results_json: {what}: {a} here, {b} in build_overview")


# ------------------------------------------------------------------------------------------------ per paper
def paper_2605_05755(p):
    ours = json.loads(read(f"{p}/results/ours.json"))
    printed = {}
    for line in read(f"{p}/results/results.md").splitlines():
        c = [x.strip() for x in line.split("|")]
        if len(c) > 5 and c[1] in ("sarsa", "ac") and c[3] == "5000":
            printed[(c[1], c[2])] = float(c[4])
    claims, all_vals = [], []
    for algo in ("sarsa", "ac"):
        for block in ("P12", "V21"):
            per_seed = [ours[f"{algo}/seed{s}"]["5000"][f"cosine_{block}"] for s in range(5)]
            all_vals += per_seed
            claims.append({
                "claim_id": f"2605.05755/table-1/{algo}/{block}/K=5000",
                "quantity": f"cosine similarity between the learned and the hand-built {block} block ({algo}), "
                            "after training on 5,000 sampled MDP tasks (K = 5,000)",
                "reported": printed[(algo, block)],
                "measured": min(map(abs, per_seed)),
                "measured_statistic": "smallest |cosine| over 5 training seeds (negated weights give the same "
                                      "model output, so the sign is arbitrary)",
                "measured_per_seed": per_seed,
                "tolerance": 0.01,
            })
    n, _ = bo.numbers_2605_05755()
    close(min(map(abs, all_vals)), n["min_abs_cos"], "2605.05755 min |cos|")
    return {
        "falsification_rule": rule_from_readme(p),
        "tolerance_note": "tolerance 0.01 restates the rule's example: a cosine below 0.99 would falsify the claim",
        "entrypoint": "python run_all.py --workers 8",
        "hardware": "8-vCPU x86 cloud CPU, CPU-only torch 2.8.0 (the authors used an Apple M5 laptop)",
        "runtime_min": 43,
        "runtime_note": "43 min on an 8-vCPU clean-room VM; about 60-75 min on 8 vCPUs with --workers 8, "
                        "2.5-3.5 h with --workers 1",
        "claims": claims,
        "sources": [f"{p}/results/ours.json", f"{p}/results/results.md (the Table 1 (printed) column)"],
    }


def paper_2605_27946(p):
    a = f"{p}/results/modal/seeds_cpu2/analysis"
    test = [r for r in rows(f"{a}/primary_test.csv") if int(r["step"]) >= 400]
    subsets = json.loads(read(f"{a}/subsets.json"))
    mse = {(r["row"], r["step"]): r for r in rows(f"{p}/results/mse_baseline/summary.csv")
           if r["sweep"] == "seeds_cpu2"}
    bp = mse[("backprop runs, backprop estimator", "1000")]
    sg = mse[("sg_same lr 3e-5 runs, sgprop estimator", "1000")]
    m = re.search(r"about 18x lower at step 1000 \(([\d.]+) ± [\d.]+ vs\. ([\d.]+) ± [\d.]+, ×10\^-3\)",
                  read(f"{p}/README.md"))
    if not m:
        sys.exit("make_results_json: 2605.27946: the paper's MSE values were not found in the README")
    claims = []
    for r in test:
        lo, hi, paper = float(r["t_lo"]), float(r["t_hi"]), float(r["paper_gap"])
        claims.append({
            "claim_id": f"2605.27946/table-4/reward-gap/step-{r['step']}",
            "quantity": f"evaluation reward of sgprop (SG lr {r['sg_lr']}) minus backprop at training step {r['step']}",
            "reported": paper,
            "measured": float(r["gap"]),
            "measured_ci95": [lo, hi],
            "n_seeds": int(r["n"]),
            "paper_value_above_our_upper_bound": paper > hi,
        })
    paper_ratio = float(m.group(2)) / float(m.group(1))
    ratio = float(bp["mse"]) / float(sg["mse"])
    claims.append({
        "claim_id": "2605.27946/table-4/gradient-mse-ratio/step-1000",
        "quantity": "gradient-estimation MSE at step 1000, backprop divided by sgprop",
        "reported": paper_ratio,
        "measured": ratio,
        "reproduces": True,
        "note": "an estimator that always outputs zero has a lower MSE than both, so the ratio does not show "
                "more accurate gradients",
        "sgprop_mse_over_zero_estimator_mse": float(sg["mse_over_zero"]),
        "backprop_mse_over_zero_estimator_mse": float(bp["mse_over_zero"]),
    })
    n, _ = bo.numbers_2605_27946()
    close(min(float(r["gap"]) for r in test), n["gap_min"], "2605.27946 gap min")
    close(max(float(r["t_hi"]) for r in test), n["upper_max"], "2605.27946 upper max")
    close(ratio, n["mse_ratio"], "2605.27946 MSE ratio")
    close(paper_ratio, n["paper_mse_ratio"], "2605.27946 paper MSE ratio")
    return {
        "falsification_rule": rule_from_readme(p),
        "subset_check": {
            "n_three_seed_subsets": subsets["n_subsets"],
            "subsets_reaching_the_paper_at_all_four_steps":
                round(subsets["selected_gap_ge_paper_all_steps"] * subsets["n_subsets"]),
            "seeds": subsets["seeds"],
        },
        "entrypoint": "bash falsify.sh (seeds 0-9 on Modal, compared with the committed table); full run: "
                      "modal run modal_app.py::table4, modal run modal_app.py::seeds, "
                      "modal run modal_app.py::aggregate",
        "hardware": "Modal: one T4 container per run for the authors' Table 4 sweep (48 runs), 1-core CPU "
                    "containers for the 40 seeds (240 runs); the first ML Intern run used a Hugging Face "
                    "t4-small GPU",
        "runtime_min": 19,
        "runtime_note": "full run: about 17 min for the two sweeps at the same time, then about 2 min for the "
                        "aggregation; falsify.sh alone about 9 min",
        "claims": claims,
        "sources": [f"{a}/primary_test.csv", f"{a}/subsets.json", f"{p}/results/mse_baseline/summary.csv",
                    f"{p}/README.md (the paper's MSE values, from the claim's sentence)"],
    }


def paper_2509_23209(p):
    claims, src = [], []
    for seed in (0, 1):
        rel = f"{p}/results/seed{seed}/summary.json"
        src.append(rel)
        s = json.loads(read(rel))
        for task, t in s["tasks"].items():
            for arm in ("zero", "frozen"):
                c = t["paired"][arm]
                claims.append({
                    "claim_id": f"2509.23209/table-11/{task}/{arm}/training-seed-{seed}",
                    "quantity": f"drop in average episode return when the value token is {arm} ({task}, "
                                f"our checkpoint of training seed {seed}, epoch 15)",
                    "reported": 2 * c["threshold_half_paper_drop"],
                    "measured": c["mean_drop"],
                    "measured_ci95": c["ci95"],
                    "n_streams": 20,  # the decision rule's 20 paired stream seeds (t interval, df 19)
                    "streams_with_a_drop": c["streams_with_drop"],
                    "threshold": c["threshold_half_paper_drop"],
                    "outcome": c["outcome"],
                    "normal_return": t["arms"]["normal"]["aer_mean"],
                })
    n, _ = bo.numbers_2509_23209()
    for seed in (0, 1):
        drops = [c["measured"] for c in claims if c["claim_id"].endswith(f"seed-{seed}")]
        close(min(drops), n[f"seed{seed}_drop_min"], f"2509.23209 seed {seed} drop min")
        close(max(drops), n[f"seed{seed}_drop_max"], f"2509.23209 seed {seed} drop max")
    return {
        "falsification_rule": "Decision rule, fixed before any intervention run (README): per task and arm, "
                              "the cell holds if the 95% t interval of the paired drop starts above 0 and the "
                              "mean drop is at least T = half the paper's drop; it fails if the interval ends "
                              "below T. Verified if all four cells hold, falsified if any cell fails, "
                              "inconclusive otherwise.",
        "scope": "The authors release no checkpoint, so the checkpoints are ours (two training seeds).",
        "entrypoint": "./run.sh",
        "hardware": "local NVIDIA GB10 GPU (aarch64); x86 check of the evaluation on a Modal T4 "
                    "(the authors used one RTX 3090)",
        "runtime_min": 577,
        "runtime_note": "per training seed, end to end: 9 h 37 min (seed 0) and 9 h 38 min (seed 1)",
        "claims": claims,
        "sources": src,
    }


def paper_2603_20103(p):
    per_seed = rows(f"{p}/results/per_seed.csv")
    groups = {}
    for r in per_seed:
        groups.setdefault((r["k"], r["gamma"], r["d"]), []).append(float(r["return_top1"]))
    paper = {(r["k"], r["gamma"], r["d"]): r["paper"] for r in rows(f"{p}/results/summary.csv")
             if r["checkpoint"] == "top1"}
    claims = []
    for key in sorted(groups, key=lambda x: (-int(x[0]), float(x[1]), int(x[2]))):
        v = groups[key]
        mean = statistics.fmean(v)
        h = 1.96 * statistics.pstdev(v) / math.sqrt(len(v))  # the authors' interval
        text = paper[key]
        num = float(re.sub(r"[^\d.]", "", text))
        k, gamma, d = key
        claims.append({
            "claim_id": f"2603.20103/figure-4/k={k}/gamma={gamma}/d={d}",
            "quantity": f"success rate (mean test return over 50 episodes), action repetition k = {k}, "
                        f"gamma = {gamma}, d = {d}, best validation checkpoint",
            "reported": num,
            "reported_text": text + (" (an upper bound read off the paper's plot)" if "<=" in text
                                     else " (read off the paper's plot)"),
            "measured": mean,
            "measured_ci95": [mean - h, mean + h],
            "interval_note": "the authors' interval: 1.96 x population standard deviation / sqrt(n)",
            "n_seeds": len(v),
        })
    n, _ = bo.numbers_2603_20103()
    close(claims[0]["measured"], n["k10"], "2603.20103 k = 10")
    close(max(c["measured"] for c in claims if "/k=1/" in c["claim_id"]), n["best_k1"], "2603.20103 best k = 1")
    return {
        "falsification_rule": rule_from_readme(p),
        "entrypoint": "./run.sh all",
        "hardware": "local NVIDIA GB10 GPU (aarch64, CUDA 13), runs side by side under MPS "
                    "(the authors used an RTX 2080 Ti)",
        "runtime_note": "35 runs of 1M steps; about 12-13 h per run with 10 side by side",
        "claims": claims,
        "sources": [f"{p}/results/per_seed.csv", f"{p}/results/summary.csv (the paper's values)"],
    }


def paper_2605_25267(p):
    paired = json.loads(read(f"{p}/results/summary_paired.json"))
    key = "seed42_epoch130"
    d = paired[key]
    readme = read(f"{p}/README.md")
    m = re.search(r"raises mean per-episode return over in-context adaptation from ([\d.]+) to ([\d.]+) "
                  r"\(\+\d+%\) while lowering mean per-episode cost from ([\d.]+) to ([\d.]+)", readme)
    e = re.search(r"\*\*inconclusive\*\* for the ([\d,]+)-epoch claim", readme)
    if not (m and e):
        sys.exit("make_results_json: 2605.25267: the paper's values were not found in the README")
    r0, r1, c0, c1 = map(float, m.groups())
    paper_epochs = int(e.group(1).replace(",", ""))
    claims = []
    for what, paper_value in (("return", r1 - r0), ("cost", c1 - c0)):
        x = d[what]
        claims.append({
            "claim_id": f"2605.25267/safedarkroom-ood/{what}-difference",
            "quantity": f"mean per-episode {what}, SCARED + Q-Barrier minus SCARED, on {d['num_tasks']} "
                        "edge-oriented out-of-distribution test tasks",
            "reported": paper_value,
            "measured": x["per_task_mean_diff"],
            "measured_se": x["per_task_sem_diff"],
            "n_tasks": d["num_tasks"],
            "tasks_where_shielded_is_better": x["tasks_B_better"],
        })
    n, _ = bo.numbers_2605_25267()
    close(claims[0]["measured"], n["return_diff"], "2605.25267 return diff")
    close(claims[1]["measured"], n["cost_diff"], "2605.25267 cost diff")
    close(claims[0]["reported"], n["paper_return_gain"], "2605.25267 paper return gain")
    return {
        "falsification_rule": rule_from_readme(p),
        "scale": {"paper_training_epochs": paper_epochs, "our_training_epochs": int(key.split("epoch")[1]),
                  "training_seeds": 1, "seed": 42},
        "entrypoint": "./run.sh (setup, released-checkpoint check, Modal training, fetch, local evaluation, "
                      "aggregation); modal_app.py holds the Modal stages",
        "hardware": "Modal: both agents trained in one H100 container; evaluation on a local GPU "
                    "(the authors used A100 or H100 80 GB)",
        "runtime_note": "training to epoch 130: 52,458 s container wall time on one H100; one full evaluation "
                        "1 h 42 min to 1 h 49 min with two running at the same time",
        "claims": claims,
        "sources": [f"{p}/results/summary_paired.json",
                    f"{p}/README.md (the paper's values, from the claim's sentence)"],
    }


BUILDERS = {
    "2605.05755": paper_2605_05755,
    "2605.27946": paper_2605_27946,
    "2509.23209": paper_2509_23209,
    "2603.20103": paper_2603_20103,
    "2605.25267": paper_2605_25267,
}


def build():
    overview = {p["id"]: p for p in json.loads(read("overview/data.json"))["papers"]}
    out = {}
    for aid, fn in BUILDERS.items():
        o = overview[aid]
        folder = bo.FOLDERS[aid]
        body = fn(folder)
        doc = {
            "arxiv_id": aid,
            "title": o["title"],
            "claim_card": f"{ORG_PAPERS}#{aid}",
            "verdict": o["verdict"],
        }
        if o["qualifier"]:
            doc["verdict_qualifier"] = o["qualifier"]
        doc["agent"] = o["agent"]
        for c in body["claims"]:
            c["reported"] = round(c["reported"], 6)
        doc.update(body)
        doc["fields"] = SCHEMA_NOTE
        doc["generated_by"] = "scripts/make_results_json.py"
        out[f"{folder}/results.json"] = json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    return out


def main():
    files = build()
    if "--check" in sys.argv:
        bad = [rel for rel, text in files.items()
               if not (ROOT / rel).exists() or (ROOT / rel).read_text(encoding="utf-8") != text]
        for rel in bad:
            print(f"DIFF {rel}")
        print("results.json check:", "PASS" if not bad else f"{len(bad)} file(s) differ")
        sys.exit(1 if bad else 0)
    for rel, text in files.items():
        (ROOT / rel).write_text(text, encoding="utf-8")
        print(f"wrote {rel} ({len(json.loads(text)['claims'])} claims)")


if __name__ == "__main__":
    main()
