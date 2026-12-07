"""Render the model card (hub/model_card.md) for the checkpoint model repo.

Every number comes from the committed result files through scripts/hub_facts.py; the results table and the
model-index metadata are generated here from the same facts. A literal decimal number in the template fails
the build (hub_facts.check_template), except the few fixed ones in ALLOW.
Usage: python scripts/make_model_card.py OUT.md --model M --space S --dataset D [--explainer E] [--draft]
       (--explainer omitted: the explainer link is left out; --draft: before results/model_card_test.json exists)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hub_facts  # noqa: E402

GITHUB = "https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2509.23209-cv-icrl"
ALLOW = {"0.9", "1,000", "2509.23209", "3.9", "4.0"}  # reward formula; validation rows; arXiv id; Python 3.9; CC BY 4.0
ARM_LABEL = {"normal": "normal (deployed)", "zero": "zero", "frozen": "frozen", "frozen_final": "frozen_final (ours, exploratory)"}


def results_table(f):
    rows = ["| Task | Arm | Paper AER | These checkpoints: AER | Success rate | Episodes / stream | Paired drop vs normal [95% CI] |",
            "|---|---|---|---|---|---|---|"]
    for k in ("sc", "bup"):
        for arm in ("normal", "zero", "frozen", "frozen_final"):
            paper = f.get(f"{k}_paper_{arm}", "–")
            drop = f.get(f"{k}_drop_{arm}", "–")
            if arm == "frozen_final":
                drop = f"{f[f'{k}_ff_diff']} (normal minus frozen_final)"
            rows.append(f"| {f[f'{k}_name']} | {ARM_LABEL[arm]} | {paper} | **{f[f'{k}_{arm}']}** | "
                        f"{f[f'{k}_{arm}_success']} | {f[f'{k}_{arm}_eps']} | {drop} |")
    return "\n".join(rows)


def model_index(f, name):
    """model-index metadata: one result per task, one metric per arm (AER mean over 20 streams)."""
    lines = ["model-index:", f"  - name: {name}", "    results:"]
    for k in ("sc", "bup"):
        env = hub_facts.TASKS[k]
        lines += ["      - task:", "          type: reinforcement-learning", "          name: Reinforcement Learning",
                  "        dataset:", f"          name: {env}", f"          type: {env}",
                  "        metrics:"]
        for arm in ("normal", "zero", "frozen", "frozen_final"):
            sd = f[f"{k}_{arm}_sd"]
            what = {"normal": "normal value-token write-back", "zero": "value token zeroed",
                    "frozen": "value token frozen at the first prediction",
                    "frozen_final": "value token held at the normal run's final value, exploratory"}[arm]
            lines += [f"          - type: aer_{arm}", f"            value: {f[f'{k}_{arm}_mean']}",
                      f"            name: AER, {what} (mean of 20 streams, population SD {sd})",
                      "            verified: false"]
    return "\n".join(lines)


def x86_facts():
    """The x86 check (README, Re-running): results_x86/compare.json (scripts/compare_x86.py) and the x86 aggregation.

    Kept here, not in hub_facts.py, which is an input of the explainer build."""
    c = json.loads((HERE.parent / "results_x86/compare.json").read_text())
    x = json.loads((HERE.parent / "results_x86/seed0/summary.json").read_text())
    total = 20 * len(c["identity"])
    identical = sum(v["streams_with_identical_episode_returns"] for v in c["identity"].values())
    # the card says that every AER is the same: true only if every stream matched and every level agreed
    assert identical == total and all(v["delta"] == 0 for v in c["noise"].values()) and c["exact_all"] \
        and c["close_all"] and c["conclusion_same"], "rewrite the x86-check line of hub/model_card.md for this outcome"
    return {"x86_verdict": x["verdict_by_rule"], "x86_streams_total": str(total),
            "x86_v0_max_diff": f"{max(v['max_abs_diff'] for v in c['close'].values()):.1e}"}


def seed1_facts(f):
    """The second training seed (README, Results, Second training seed): results/seed1/summary.json. Its checkpoints
    are not in the model repo; the card reports its outcome under Limits. Card-only, like x86_facts."""
    s = json.loads((HERE.parent / "results/seed1/summary.json").read_text())
    fmt = hub_facts.fmt
    out = {}
    for k, env in hub_facts.TASKS.items():
        t = s["tasks"][env]
        out[f"s1_{k}_normal"] = f"{fmt(t['arms']['normal']['aer_mean'])} ± {fmt(t['arms']['normal']['aer_pop_sd'])}"
        for arm in ("zero", "frozen"):
            p = t["paired"][arm]
            out[f"s1_{k}_drop_{arm}"] = f"{fmt(p['mean_drop'])} [{fmt(p['ci95'][0])}, {fmt(p['ci95'][1])}]"
        out[f"s1_{k}_ckpt_sha8"] = t["arms"]["normal"]["checkpoint_sha256"][:8]
    # the card says that the second seed passes the gate and that all four of its cells hold, as this seed's do
    assert all(g["passes"] for g in s["gate"].values()) and set(s["cells"].values()) == {"holds"} \
        and s["verdict_by_rule"] == f["verdict"], "rewrite the training-seed line of hub/model_card.md for this outcome"
    return out


def quick_facts():
    """The short evaluation's score for the card's quick start: the evaluator's aggregate in
    results/model_card_test.json (local copy of the files) and results/model_card_test_hub.json (download from the
    Hub). Card-only, like x86_facts."""
    runs = [json.loads((HERE.parent / f"results/{name}.json").read_text())
            for name in ("model_card_test", "model_card_test_hub")]
    agg = [r["short_eval_aggregate"] for r in runs]
    # the quick start says both runs gave this score
    assert agg[0] == agg[1], "the two card-test runs differ: rewrite the quick start of hub/model_card.md"
    a = agg[0]
    return {"card_test_aer": f"{a['aer_mean']:.3f}", "card_test_aer_sd": f"{a['aer_std']:.3f}",
            "card_test_success": f"{a['success_rate_mean']:.0%}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--space", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--explainer", default="")
    ap.add_argument("--draft", action="store_true", help="before the card test: timing left as DRAFT")
    a = ap.parse_args()
    f = hub_facts.facts()
    missing = [k for k in ("card_test_eval_seconds", "card_test_load_seconds") if k not in f]
    if missing and not a.draft:
        sys.exit(f"results/model_card_test.json missing: run scripts/test_model_card.py first ({missing})")
    if a.draft:
        f.update({k: "DRAFT" for k in ("card_test_eval_seconds", "card_test_load_seconds", "card_test_threads",
                                       "card_test_arch", "card_test_torch")})
        f.update({"card_test_streams": "2", "card_test_steps": "200"})
        f.update({k: "DRAFT" for k in ("card_test_aer", "card_test_aer_sd", "card_test_success")})
    else:
        f.update(quick_facts())
    f.update(x86_facts())
    f.update(seed1_facts(f))
    text = (HERE.parent / "hub/model_card.md").read_text()
    text = hub_facts.render(text, f, allow=ALLOW)
    if not a.explainer:
        text = "\n".join(l for l in text.splitlines() if "__EXPLAINER__" not in l) + "\n"
    text = (text.replace("__MODEL_INDEX__", model_index(f, a.model.split("/")[-1]))
            .replace("__RESULTS_TABLE__", results_table(f))
            .replace("__MODEL__", a.model).replace("__SPACE__", a.space).replace("__DATASET__", a.dataset)
            .replace("__EXPLAINER__", a.explainer).replace("__GITHUB__", GITHUB))
    if "__" in text.split("---", 2)[2].replace("__init__", ""):
        left = [w for w in text.split() if w.count("__") >= 2]
        sys.exit(f"unfilled placeholder: {left[:5]}")
    Path(a.out).write_text(text)
    # the metadata must parse, and its values must equal the facts
    from huggingface_hub import ModelCard
    card = ModelCard(text)
    res = card.data.eval_results
    assert len(res) == 8, len(res)
    for r in res:
        k = "sc" if "SimpleCrossing" in r.dataset_type else "bup"
        arm = r.metric_type.removeprefix("aer_")
        assert f"{r.metric_value:.3f}" == f[f"{k}_{arm}_mean"], (r.metric_type, r.metric_value)
    print(json.dumps({"out": a.out, "eval_results": len(res), "license": card.data.license}))


if __name__ == "__main__":
    main()
