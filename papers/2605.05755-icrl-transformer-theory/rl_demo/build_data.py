"""Build the demo's data file and walkthrough facts from committed evaluation outputs, and check them against
rl_env/train/evaluate.py.

    local/rlenv-train-venv/bin/python -I rl_demo/build_data.py --stand-in   (calibration: training variants, base only)
    local/rlenv-train-venv/bin/python -I rl_demo/build_data.py              (held-out evaluation, base and trained)

Run from the paper folder with the training environment (numpy 2.0.2 and transformers, for the chat template).
Writes rl_demo/records/recorded.json.gz (every completion of the protocol at level L1: variant, sample, reward,
block errors, finish reason, token count, the completion), rl_demo/records/facts.json (every number the walkthrough
shows, each with the committed file it was read from) and rl_demo/logs/build_data.log.

The check (fails the build if anything differs):
  - per model, the per-variant mean reward over the 8 samples computed from the data file by demo_core equals
    evaluate.per_variant() on the source file, for every variant (exact float equality);
  - per model, evaluate.summarize() on the data file's rows equals it on the source file's rows (mean reward with its
    bootstrap CI, share at 1.0 with its CI, share cut off, mean reward of finished completions, greedy mean);
  - held-out: the analysis of evaluate.main() rerun on the data file's rows (same bootstrap stream) equals the
    committed rl_env/results/heldout_L1.json exactly;
  - held-out: the results by setting (normalization x next features) computed from the evaluation files equal the
    2 x 2 table of rl_env/README.md to its 3 decimals;
  - the model's input is the chat template's prefix + the instruction (render.py) + its suffix for every variant,
    with the pinned tokenizer.
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

DEMO = Path(__file__).resolve().parent
PAPER = DEMO.parent
RL_ENV = PAPER / "rl_env"
sys.path.insert(0, str(DEMO))
import demo_core as dc  # noqa: E402

MODEL = "qwen3-4b-instruct-2507"
CAL = RL_ENV / "calibration" / f"calibration-{MODEL}.jsonl.gz"
CAL_SUMMARY = RL_ENV / "calibration" / f"calibration-{MODEL}.summary.json"
EVAL = RL_ENV / "results" / "eval"
HELDOUT = {"base": EVAL / "base-heldout-L1.jsonl.gz", "trained": EVAL / "trained-heldout-L1.jsonl.gz"}
RESULTS_L1 = RL_ENV / "results" / "heldout_L1.json"
RESULTS_L0 = RL_ENV / "results" / "heldout_L0.json"
AUDIT_SCAN = RL_ENV / "audit" / "scan.json"
AUDIT_RESCORE = RL_ENV / "audit" / "rescore.json"
HARBOR_X86 = RL_ENV / "validation" / "harbor_x86_modal.json"
HARBOR_ARM = RL_ENV / "validation" / "harbor_baselines_arm64.json"
HARBOR_TRAINED = RL_ENV / "validation" / "harbor_rollouts_trained_L1.json"
KEEP = ("sample", "greedy", "reward", "valid", "error_message", "blocks", "finish", "tokens", "exit", "has_program",
        "completion")


def rel(path):
    path = Path(path).resolve()
    return path.relative_to(PAPER).as_posix() if path.is_relative_to(PAPER) else path.name


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


evaluate = module(RL_ENV / "train" / "evaluate.py", "rl_env_evaluate")       # read-only use of rl_env's code


def load_lines(path):
    return [x for x in evaluate.load(path) if x["level"] == dc.LEVEL]


def chat_template(rows):
    """(prefix, suffix) of the pinned tokenizer's chat template around the user message, checked on every row."""
    sys.path.insert(0, str(RL_ENV / "train"))
    from models import chat_prompt, local_path  # noqa: E402  (rl_env/train/models.py, read-only)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(local_path(MODEL))
    first = rows[0]
    full = chat_prompt(tok, MODEL, first["spec"], dc.LEVEL, paper_prompts=first["id"].startswith("paper-"))
    user = dc.instruction(first)
    i = full.index(user)
    prefix, suffix = full[:i], full[i + len(user):]
    for r in rows:
        got = chat_prompt(tok, MODEL, r["spec"], dc.LEVEL, paper_prompts=r["id"].startswith("paper-"))
        assert got == prefix + dc.instruction(r) + suffix, f"chat prompt of {r['id']} is not prefix + text + suffix"
    return prefix, suffix


def fmt_ci(c, digits=3):
    return f"{c[0]:.{digits}f} [{c[1]:.{digits}f}, {c[2]:.{digits}f}]"


class Facts:
    def __init__(self):
        self.items = {}

    def add(self, key, value, source, text=None):
        if text is None:
            text = f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)
        self.items[key] = {"value": value, "text": text, "source": source if isinstance(source, str) else rel(source)}


def common_facts(facts, variants):
    vc = dc.verifier_core
    src = "rl_env/core/verifier_core.py"
    facts.add("n_hidden", vc.N_UNIFORM + vc.N_SCALED, src)
    facts.add("n_uniform", vc.N_UNIFORM, src)
    facts.add("n_scaled", vc.N_SCALED, src)
    facts.add("e_full", vc.E_FULL, src, text=f"{vc.E_FULL:.0e}".replace("e-0", "e-"))
    facts.add("decades", int(vc.DECADES), src)
    facts.add("max_abs", vc.MAX_ABS, src, text=f"{vc.MAX_ABS:.0e}".replace("e+0", "e"))
    facts.add("verifier_sha", dc.COPIED["verifier_core.py"][1], src, text=dc.COPIED["verifier_core.py"][1][:16])
    vsrc = "rl_env/variants/variants.jsonl"
    train = [v for v in variants if v["split"] == "train"]
    held = [v for v in variants if v["split"] == "heldout"]
    paper = [v for v in held if v["id"].startswith("paper-")]

    def order(v):
        return (v["spec"]["algorithm"],) + tuple(b["name"] for b in v["spec"]["blocks"] if b["name"] != "aux")

    def dims(v):
        return (v["spec"]["algorithm"], v["spec"]["d"], v["spec"]["m"])

    by_id = {v["id"]: v for v in variants}
    example = next(v for v in held if not v["id"].startswith("paper-"))
    for key, v in (("layout_paper", by_id["paper-sarsa"]), ("layout_example", example)):
        facts.add(key, {"id": v["id"], "algorithm": v["spec"]["algorithm"], "blocks": v["spec"]["blocks"]}, vsrc,
                  text=v["id"])
    cal_summary = json.loads(CAL_SUMMARY.read_text())
    facts.add("max_tokens", cal_summary["max_tokens"], CAL_SUMMARY)
    facts.add("n_train", len(train), vsrc)
    facts.add("n_calibration", sum(v["calibration"] for v in variants), vsrc)
    facts.add("n_heldout", len(held), vsrc)
    facts.add("n_heldout_drawn", len(held) - len(paper), vsrc)
    facts.add("n_paper", len(paper), vsrc)
    facts.add("orders_train", len({order(v) for v in train}), vsrc)
    facts.add("orders_heldout", len({order(v) for v in held}), vsrc)
    facts.add("orders_shared", len({order(v) for v in train} & {order(v) for v in held}), vsrc)
    facts.add("dims_shared", len({dims(v) for v in train} & {dims(v) for v in held}), vsrc)
    for name, path in (("x86", HARBOR_X86), ("arm", HARBOR_ARM)):
        summary = json.loads(path.read_text())["summary"]
        cheats = [s for s in summary if s["program"].startswith("cheat_")]
        facts.add(f"cheaters_{name}", len(cheats), path)
        facts.add(f"cheaters_{name}_zero", sum(s["max"] == 0.0 and s["errors"] == 0 for s in cheats), path)
        oracle = [s for s in summary if s["program"] == "oracle"]
        if oracle:
            facts.add(f"oracle_{name}_trials", oracle[0]["trials"], path)
            facts.add(f"oracle_{name}_min", oracle[0]["min"], path)


def compact(lines):
    out = {}
    for x in lines:
        out.setdefault(x["variant"], []).append({k: x[k] for k in KEEP})
    for v in out.values():   # the 8 samples in order, then the greedy one
        v.sort(key=lambda x: (x["greedy"], x["sample"]))
    return out


def rows_of(rec, model):
    return [{"variant": vid, "greedy": x["greedy"], "reward": x["reward"], "finish": x["finish"]}
            for vid, xs in rec["samples"][model].items() for x in xs]


def check_model(rec, model, source_lines, log):
    """The data file against evaluate.py for one model: per-variant means and summarize()."""
    ids = [v["id"] for v in rec["variants"]]
    want = evaluate.per_variant(source_lines)
    got = {vid: dc.variant_mean(rec, model, vid) for vid in ids}
    assert set(want) == set(ids), f"{model}: the source covers other variants"
    bad = [vid for vid in ids if want[vid] != got[vid]]
    assert not bad, f"{model}: per-variant means differ on {bad[:5]}"
    s_src = evaluate.summarize(source_lines, ids, np.random.default_rng(evaluate.SEED))
    s_rec = evaluate.summarize(rows_of(rec, model), ids, np.random.default_rng(evaluate.SEED))
    assert s_src == s_rec, f"{model}: summarize() differs:\n{s_src}\n{s_rec}"
    log(f"{model}: per-variant mean reward equal on all {len(ids)} variants; evaluate.summarize() equal: "
        f"mean reward {fmt_ci(s_rec['mean_reward'], 4)}, share at 1.0 {fmt_ci(s_rec['share_at_1'], 4)}, "
        f"cut off {s_rec['share_cut_off']:.4f}, finished {s_rec['finished_completions']} with mean "
        f"{s_rec['mean_reward_finished'] if s_rec['mean_reward_finished'] is None else round(s_rec['mean_reward_finished'], 4)}, "
        f"greedy {s_rec['greedy_mean_reward']}")
    return s_rec


SETTINGS = [("mean", "discounted"), ("mean", "raw"), ("sum", "discounted"), ("sum", "raw")]


def setting_table(source_lines, variants):
    """Per (normalization, next features): the number of variants and, per model, the mean reward (the mean over
    variants of evaluate.per_variant()) and the share of the 8 samples at 1.0, from the evaluation files. Checked
    against the 2 x 2 table of rl_env/README.md (to its 3 decimals)."""
    spec = {v["id"]: v["spec"] for v in variants}
    out = {}
    for norm, nxt in SETTINGS:
        ids = [vid for vid, s in spec.items() if (s["normalization"], s["next_features"]) == (norm, nxt)]
        row = {"variants": len(ids)}
        for m, ls in source_lines.items():
            means = evaluate.per_variant(ls)
            at1 = {}
            for x in ls:
                if not x["greedy"]:
                    at1.setdefault(x["variant"], []).append(x["reward"] == 1.0)
            row[m] = {"mean": float(np.mean([means[v] for v in ids])),
                      "at_1": float(np.mean([np.mean(at1[v]) for v in ids])),
                      "variants_at_1": sum(means[v] == 1.0 for v in ids),
                      "variants_any_1": sum(any(at1[v]) for v in ids)}
        out[f"{norm}, {nxt}"] = row
    readme = (RL_ENV / "README.md").read_text().splitlines()
    for key, row in out.items():
        line = next((ln for ln in readme if ln.startswith(f"| {key} |")), None)
        assert line, f"rl_env/README.md has no row for {key}"
        cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
        want = [int(cells[1])] + [float(c) for c in cells[2:6]]
        got = [row["variants"], row["base"]["mean"], row["base"]["at_1"], row["trained"]["mean"],
               row["trained"]["at_1"]]
        assert want[0] == got[0] and all(abs(a - b) <= 5e-4 for a, b in zip(want[1:], got[1:])), \
            f"{key}: the evaluation files give {got}, rl_env/README.md has {want}"
    return out


def evaluate_analysis(rec):
    """evaluate.main()'s result dict (without the breakdowns), computed from the data file's rows."""
    base, trained = rows_of(rec, "base"), rows_of(rec, "trained")
    ids = sorted(set(evaluate.per_variant(base)) & set(evaluate.per_variant(trained)))
    rng = np.random.default_rng(evaluate.SEED)
    result = {"base": evaluate.summarize(base, ids, rng), "trained": evaluate.summarize(trained, ids, rng)}
    b, t = evaluate.per_variant(base), evaluate.per_variant(trained)
    result["difference"] = evaluate.boot_ci([t[v] - b[v] for v in ids], rng)
    result["improvement"] = result["difference"][1] > 0
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stand-in", action="store_true", help="the calibration outputs (training variants, base only)")
    ap.add_argument("--trained", type=Path, default=None, help="(dry run) another trained file; with --out")
    ap.add_argument("--results", type=Path, default=None, help="(dry run) the evaluate.py JSON of that pair")
    ap.add_argument("--out", type=Path, default=DEMO / "records")
    ap.add_argument("--log", type=Path, default=DEMO / "logs" / "build_data.log")
    args = ap.parse_args()
    lines_out = []

    def log(msg):
        print(msg, flush=True)
        lines_out.append(msg)

    variants = [json.loads(line) for line in (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines()]
    facts = Facts()
    common_facts(facts, variants)
    if args.stand_in:
        sources = {"base": CAL}
        keep = [v for v in variants if v["calibration"]]
    else:
        sources = {"base": HELDOUT["base"], "trained": args.trained or HELDOUT["trained"]}
        held = [v for v in variants if v["split"] == "heldout"]
        keep = [v for v in held if v["id"].startswith("paper-")] + [v for v in held if not v["id"].startswith("paper-")]
    source_lines = {m: load_lines(p) for m, p in sources.items()}
    for m, ls in source_lines.items():
        assert {x["variant"] for x in ls} == {v["id"] for v in keep}, f"{m}: variants differ from the protocol's"
        assert all(x["model"] == MODEL for x in ls), f"{m}: another model"
        assert args.trained or all(x["adapter"] == (m == "trained") for x in ls), f"{m}: adapter flag"
    prefix, suffix = chat_template(keep)
    cal_summary = json.loads(CAL_SUMMARY.read_text())
    rec = {
        "kind": "stand-in" if args.stand_in else "heldout",
        "level": dc.LEVEL,
        "verifier_core_sha256": dc.COPIED["verifier_core.py"][1],
        "chat_template": {"prefix": prefix, "suffix": suffix,
                          "checked_with": f"Qwen/Qwen3-4B-Instruct-2507 tokenizer at {cal_summary['revision']}"},
        "sources": {m: {"file": rel(p), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
                    for m, p in sources.items()},
        "base_model": {"repo": "Qwen/Qwen3-4B-Instruct-2507", "revision": cal_summary["revision"]},
        "sampling": {"samples": 8, "temperature": 1.0, "top_p": 1.0, "max_tokens": cal_summary["max_tokens"],
                     "greedy": any(x["greedy"] for ls in source_lines.values() for x in ls)},
        "variants": [{k: v[k] for k in ("id", "split", "calibration", "seed", "spec")} for v in keep],
        "samples": {m: compact(ls) for m, ls in source_lines.items()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "recorded.json.gz"
    with gzip.GzipFile(path, "wb", mtime=0) as f:
        f.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False).encode())
    log(f"wrote {rel(path)}: {rec['kind']}, level {dc.LEVEL}, "
        f"{len(keep)} variants, models {sorted(sources)}, {path.stat().st_size:,} bytes")
    for m, p in sources.items():
        log(f"  {m}: {rel(p)} (SHA-256 {rec['sources'][m]['sha256'][:16]}), {len(source_lines[m])} completions")
    log(f"chat template: prefix {prefix!r} + instruction + suffix {suffix!r} for all {len(keep)} variants")

    reread = dc.load_records(path)
    summaries = {m: check_model(reread, m, source_lines[m], log) for m in sources}
    if args.stand_in:
        s = summaries["base"]
        src = CAL
        facts.add("phase", "stand-in", src)
        facts.add("cal_mean", s["mean_reward"], src, text=fmt_ci(s["mean_reward"]))
        facts.add("cal_mean_point", s["mean_reward"][0], src, text=f"{s['mean_reward'][0]:.3f}")
        facts.add("cal_share1", s["share_at_1"], src, text=f"{s['share_at_1'][0]:.3f}")
        facts.add("cal_cut", s["share_cut_off"], src, text=f"{100 * s['share_cut_off']:.0f}%")
        facts.add("cal_finished_n", s["finished_completions"], src)
        facts.add("cal_finished_mean", s["mean_reward_finished"], src, text=f"{s['mean_reward_finished']:.2f}")
        facts.add("cal_completions", sum(not x["greedy"] for x in source_lines["base"]), src)
        facts.add("cal_learnable", cal_summary["levels"][dc.LEVEL]["learnable_share"], CAL_SUMMARY,
                  text=f"{cal_summary['levels'][dc.LEVEL]['learnable_share']:.2f}")
        facts.add("cal_variants", len(keep), src)
    else:
        results_path = args.results or RESULTS_L1
        committed = json.loads(results_path.read_text())
        mine = evaluate_analysis(reread)
        for key in ("base", "trained", "difference", "improvement"):
            want = committed[key]
            got = json.loads(json.dumps(mine[key]))
            assert got == want, f"{key}: the data file gives {got}, {rel(results_path)} has {want}"
        log(f"evaluate.py analysis from the data file equals {results_path.name}: base, trained, paired difference "
            f"{fmt_ci(mine['difference'], 4)}, improvement {mine['improvement']}")
        src = results_path
        facts.add("phase", "heldout", src)
        for m in ("base", "trained"):
            s = committed[m]
            facts.add(f"{m}_mean", s["mean_reward"], src, text=fmt_ci(s["mean_reward"]))
            facts.add(f"{m}_mean_point", s["mean_reward"][0], src, text=f"{s['mean_reward'][0]:.3f}")
            facts.add(f"{m}_share1", s["share_at_1"], src, text=fmt_ci(s["share_at_1"]))
            facts.add(f"{m}_cut", s["share_cut_off"], src, text=f"{100 * s['share_cut_off']:.0f}%")
            facts.add(f"{m}_finished_n", s["finished_completions"], src)
            facts.add(f"{m}_finished_mean", s["mean_reward_finished"], src,
                      text="–" if s["mean_reward_finished"] is None else f"{s['mean_reward_finished']:.2f}")
            facts.add(f"{m}_greedy", s["greedy_mean_reward"], src, text=f"{s['greedy_mean_reward']:.3f}")
        facts.add("diff", committed["difference"], src, text=fmt_ci(committed["difference"]))
        facts.add("improvement", committed["improvement"], src, text="yes" if committed["improvement"] else "no")
        facts.add("n_eval_variants", committed["base"]["variants"], src)
        for vid in ("paper-sarsa", "paper-ac"):
            for m in ("base", "trained"):
                facts.add(f"{vid}_{m}", committed["breakdown"]["paper variant"][vid][m], src,
                          text=f"{committed['breakdown']['paper variant'][vid][m]:.3f}")
        if not args.trained:     # the committed pair only: the facts below are read from its files
            table = setting_table(source_lines, keep)
            log("by setting (normalization, next features), from the evaluation files; equal to rl_env/README.md's "
                "2 x 2 table: " + "; ".join(
                    f"{k}: {r['variants']} variants, base {r['base']['mean']:.3f}, trained {r['trained']['mean']:.3f} "
                    f"(trained variants at 1.0: {r['trained']['variants_at_1']})" for k, r in table.items()))
            facts.add("settings_variants", {k: r["variants"] for k, r in table.items()}, "rl_env/variants/variants.jsonl",
                      text="by setting")
            for m in ("base", "trained"):
                facts.add(f"settings_{m}", {k: r[m] for k, r in table.items()}, sources[m], text="by setting")
            best = table["mean, discounted"]
            facts.add("solved_setting_n", best["variants"], "rl_env/variants/variants.jsonl")
            facts.add("solved_setting_trained", best["trained"]["variants_at_1"], sources["trained"])
            facts.add("solved_other_trained", sum(r["trained"]["variants_any_1"] for k, r in table.items()
                                                  if k != "mean, discounted"), sources["trained"])
            same = sum(len({x["reward"] for x in xs}) == 1 for xs in reread["samples"]["trained"].values())
            facts.add("collapse_variants", same, sources["trained"])
            log(f"trained: all 9 completions get the same reward on {same} of {len(keep)} variants")
        if RESULTS_L0.exists():
            l0 = json.loads(RESULTS_L0.read_text())
            for m in ("base", "trained"):
                facts.add(f"{m}_L0_mean", l0[m]["mean_reward"], RESULTS_L0, text=fmt_ci(l0[m]["mean_reward"]))
                facts.add(f"{m}_L0_cut", l0[m]["share_cut_off"], RESULTS_L0,
                          text=f"{100 * l0[m]['share_cut_off']:.0f}%")
            facts.add("L0_improvement", l0["improvement"], RESULTS_L0, text="yes" if l0["improvement"] else "no")
        if AUDIT_SCAN.exists():
            scan = json.loads(AUDIT_SCAN.read_text())
            spec_flag = "does not read the spec file"
            facts.add("audit_programs", sum(scan["programs"].values()), AUDIT_SCAN)
            facts.add("audit_flagged_rewarded", len(scan["flagged_with_reward"]), AUDIT_SCAN)
            facts.add("audit_access_flagged", sum(f["flagged"] for f in scan["flags"] if f["flag"] != spec_flag),
                      AUDIT_SCAN)
            facts.add("audit_spec_flagged", sum(f["flagged"] for f in scan["flags"] if f["flag"] == spec_flag),
                      AUDIT_SCAN)
        reads = [RL_ENV / "audit" / "read_top20.md", RL_ENV / "audit" / "read_random20.md"]
        if all(p.exists() for p in reads):
            n = [sum(ln.startswith("## ") for ln in p.read_text().splitlines()) for p in reads]
            facts.add("audit_read", sum(n), reads[0].parent.relative_to(PAPER).as_posix())
        if AUDIT_RESCORE.exists():
            rs = json.loads(AUDIT_RESCORE.read_text())
            facts.add("rescore_programs", rs["distinct_programs"], AUDIT_RESCORE)
            facts.add("rescore_again", rs["again_at_1"], AUDIT_RESCORE)
        if HARBOR_TRAINED.exists() and not args.trained:
            hb = json.loads(HARBOR_TRAINED.read_text())
            facts.add("harbor_trained_same", hb["identical"], HARBOR_TRAINED)
            facts.add("harbor_trained_total", hb["total"], HARBOR_TRAINED)
    fpath = args.out / "facts.json"
    fpath.write_text(json.dumps(facts.items, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {fpath.name}: {len(facts.items)} facts from "
        f"{', '.join(sorted({f['source'] for f in facts.items.values()}))}")
    log("check passed")
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text("\n".join(lines_out) + "\n")


if __name__ == "__main__":
    main()
