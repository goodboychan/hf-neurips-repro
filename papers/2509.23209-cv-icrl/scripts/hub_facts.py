"""Every number that the model card and the explainer page show, read from the committed result files.

The model card (hub/model_card.md) and the explainer page (explainer/index.html) are templates. Each
number in them is a marker @@key@@ that render() fills from facts(); a literal decimal number in a
template is an error (check_template), unless it is in that template's allow list (fixed settings such
as the reward formula). So every number shown comes from:
  results/seed0/summary.json             AER per arm, paired drops, token-state checks, verdict
  results/eval/seed0/<task>/*.json       checkpoint SHA-256, preset tokens of frozen_final
  results/train/seed0/<task>/*.json      training settings and final losses
  results/loader_parity.json             uint8 loader parity and peak RSS
  scripts/aggregate.py (PAPER)           the paper's Table 11 values
  results/model_card_test.json           CPU timing of the model card test (scripts/test_model_card.py, local copy)
  results/model_card_test_hub.json       the same test after the upload, with the download from the Hub
Usage: python scripts/hub_facts.py   (prints the facts)
"""
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PAPER_DIR / "scripts"))
from aggregate import PAPER  # noqa: E402  (Table 11 values, fixed with the decision rule)

TASKS = {"sc": "MiniGrid-SimpleCrossingS9N3-v0", "bup": "MiniGrid-BlockedUnlockPickup-v0"}
SHORT = {"sc": "SimpleCrossingS9N3", "bup": "BlockedUnlockPickup"}
ARMS = ["normal", "zero", "frozen", "frozen_final", "normal_ts1", "normal_ts2"]
MINUS = "−"


def fmt(x, nd=3):
    """Python's rounding of the stored float, as in summary.md and the README, with a real minus sign."""
    s = f"{float(x):.{nd}f}"
    return MINUS + s[1:] if s.startswith("-") else s


def fmt_int(x):
    """Whole numbers (step counts); a median that ends in .5 rounds up, as written in the README."""
    return f"{int(Decimal(repr(float(x))).quantize(Decimal(1), rounding=ROUND_HALF_UP)):,}"


def pct(x, nd=1):
    return fmt(100 * x, nd) + "%"


def load_json(rel):
    return json.loads((PAPER_DIR / rel).read_text())


def facts():
    s = load_json("results/seed0/summary.json")
    f = {"verdict": s["verdict_by_rule"], "n_streams": "20", "n_steps": "8,000"}
    drops = []
    for k, env in TASKS.items():
        t = s["tasks"][env]
        f[f"{k}_name"] = SHORT[k]
        for arm in ARMS:
            a = t["arms"][arm]
            f[f"{k}_{arm}_mean"] = fmt(a["aer_mean"])
            f[f"{k}_{arm}_sd"] = fmt(a["aer_pop_sd"])
            f[f"{k}_{arm}"] = f"{fmt(a['aer_mean'])} ± {fmt(a['aer_pop_sd'])}"
            f[f"{k}_{arm}_success"] = fmt(a["success_rate_mean"])
            f[f"{k}_{arm}_eps"] = fmt(a["episodes_mean"], 1)
            f[f"{k}_{arm}_eps_min"] = str(a["episodes_min"])
            f[f"{k}_{arm}_ckpt"] = a["checkpoint_sha256"]
        for arm, (m, sd) in PAPER[env].items():
            f[f"{k}_paper_{arm}"] = f"{fmt(m)} ± {fmt(sd)}"
            f[f"{k}_paper_{arm}_mean"] = fmt(m)
        for arm in ("zero", "frozen"):
            p = t["paired"][arm]
            lo, hi = p["ci95"]
            f[f"{k}_drop_{arm}"] = f"{fmt(p['mean_drop'])} [{fmt(lo)}, {fmt(hi)}]"
            f[f"{k}_drop_{arm}_mean"] = fmt(p["mean_drop"])
            f[f"{k}_T_{arm}"] = repr(round(p["threshold_half_paper_drop"], 4))
            f[f"{k}_rule_{arm}"] = p["outcome"]
            f[f"{k}_streams_drop_{arm}"] = str(p["streams_with_drop"])
            drops.append(p["mean_drop"])
        p = t["paired_exploratory_frozen_final"]
        lo, hi = p["ci95"]
        f[f"{k}_ff_diff"] = f"{fmt(p['mean_drop'])} [{fmt(lo)}, {fmt(hi)}]"
        f[f"{k}_ff_streams_with_drop"] = str(p["streams_with_drop"])
        tok = t["tokens"]
        f[f"{k}_ff_token"] = fmt(tok["frozen_final"]["written_token"]["final_mean"])
        lo, hi = t["training_token_range"]
        f[f"{k}_train_min"], f[f"{k}_train_max"] = fmt(lo), fmt(hi)
        n = tok["normal"]["written_token"]
        f[f"{k}_normal_final_token"] = fmt(n["final_mean"])
        f[f"{k}_frac_above"] = pct(n["fraction_of_steps_above_training_token_max"])
        f[f"{k}_streams_above"] = str(n["streams_ever_above_training_token_max"])
        f[f"{k}_first_above_median"] = fmt_int(n["first_step_above_training_token_max_median"])
        f[f"{k}_last_change_median"] = fmt_int(n["last_change_step_median"])
        f[f"{k}_m0"] = fmt(tok["normal"]["first_write_back_value_mean"])
        lo, hi = tok["normal"]["first_write_back_value_range"]
        f[f"{k}_m0_lo"], f[f"{k}_m0_hi"] = fmt(lo), fmt(hi)
        for arm in ("normal", "zero", "frozen"):
            f[f"{k}_raw_last1000_{arm}"] = fmt(tok[arm]["raw_prediction"]["last_1000_steps_mean"])
        ts = [t["arms"][a]["aer_mean"] for a in ("normal", "normal_ts1", "normal_ts2")]
        f[f"{k}_noise_ts"] = " / ".join(fmt(x, 4) for x in ts)
        f[f"{k}_write_back_exact"] = str(all(tok[a]["write_back_rule_exact"] for a in tok))
        gate = s["gate"][env]
        f[f"{k}_gate"] = "passes" if gate["passes"] else "fails"
        # training run (manifest arguments and the last epoch of metrics.json)
        man = load_json(f"results/train/seed0/{env}/run_manifest.json")
        last = load_json(f"results/train/seed0/{env}/metrics.json")[-1]
        f[f"{k}_train_loss"] = fmt(last["train_loss_per_token"], 4)
        f[f"{k}_val_loss"] = fmt(last["val_loss_per_token"], 4)
        f[f"{k}_data_sha"] = man["data_sha256"]["train"]
        f[f"{k}_epochs_logged"] = str(last["epoch"])
        if k == "sc":
            a = man["args"]
            for key in ("H", "embd", "layer", "head", "num_epochs", "batch_size", "lr", "seed"):
                f[f"train_{key}"] = str(a[key])
        # the same checkpoint in every arm
        shas = {t["arms"][arm]["checkpoint_sha256"] for arm in ARMS}
        assert len(shas) == 1 and t["same_checkpoint_all_arms"], env
        f[f"{k}_ckpt_sha"] = shas.pop()
        f[f"{k}_ckpt_sha8"] = f[f"{k}_ckpt_sha"][:8]
    f["drop_min"], f["drop_max"] = fmt(min(drops), 2), fmt(max(drops), 2)
    paper_drops = [PAPER[env]["normal"][0] - PAPER[env][arm][0] for env in TASKS.values() for arm in ("zero", "frozen")]
    f["paper_drop_min"], f["paper_drop_max"] = fmt(min(paper_drops), 2), fmt(max(paper_drops), 2)
    par = load_json("results/loader_parity.json")
    assert par["identical"] and par["per_batch_losses_bitwise_equal"], "loader parity"
    f["parity_batches"] = str(par["batches"][0])
    f["parity_rss_author"] = fmt(par["max_rss_gib"][0], 1)
    f["parity_rss_uint8"] = fmt(par["max_rss_gib"][1], 1)
    ct = PAPER_DIR / "results/model_card_test.json"
    if ct.exists():
        c = json.loads(ct.read_text())
        f["card_test_eval_seconds"] = fmt(c["eval_seconds"], 1)
        f["card_test_load_seconds"] = fmt(c["load_seconds"], 1)
        f["card_test_threads"] = str(c["threads"])
        f["card_test_arch"] = c["arch"]
        f["card_test_torch"] = c["torch"]
        f["card_test_streams"] = str(c["num_envs"])
        f["card_test_steps"] = str(c["num_steps"])
    ch = PAPER_DIR / "results/model_card_test_hub.json"
    if ch.exists():
        c = json.loads(ch.read_text())
        assert c["download"] == "from the Hub"
        f["card_test_hub_eval_seconds"] = fmt(c["eval_seconds"], 1)
    return f


MARK = re.compile(r"@@([a-z0-9_]+)@@")
# a decimal number such as 0.94, .5 or 1,527; integers without a separator are allowed (sizes, seeds)
NUMBER = re.compile(r"(?<![\w.])(\d+\.\d+|\.\d+|\d{1,3}(?:,\d{3})+)(?!\w|\.\d)")


def visible_text(html):
    """What a reader of an HTML page sees: text and alt / aria-label / title / content attributes."""
    html = re.sub(r"<(style|script)\b.*?</\1>", " ", html, flags=re.S | re.I)
    attrs = re.findall(r'\b(?:alt|aria-label|title|content)="([^"]*)"', html)
    return re.sub(r"<[^>]+>", " ", html) + "\n" + "\n".join(attrs)


def check_template(text, allow=(), html=False):
    """Fail on any literal decimal number outside markers (for HTML: in the visible text), except the allowed ones."""
    bare = MARK.sub("", visible_text(text) if html else text)
    bad = sorted({m.group(1) for m in NUMBER.finditer(bare)} - set(allow))
    if bad:
        raise ValueError(f"literal numbers in the template (use @@key@@ or allow them): {bad}")


def render(text, f, allow=(), html=False):
    check_template(text, allow, html)
    missing = sorted({k for k in MARK.findall(text) if k not in f})
    if missing:
        raise KeyError(f"unknown keys in template: {missing}")
    return MARK.sub(lambda m: f[m.group(1)], text)


if __name__ == "__main__":
    for key, value in facts().items():
        print(f"{key} = {value}")
