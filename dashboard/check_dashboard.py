"""Read every logged value back from the Trackio storage and compare it with its source file.

  python dashboard/check_dashboard.py                      # local storage, the five projects
  python dashboard/check_dashboard.py --trackio-dir DIR    # e.g. the databases downloaded from the Space's bucket
  python dashboard/check_dashboard.py 2603.20103 --validation-root DIR
  python dashboard/check_dashboard.py 2509.23209 --sha256sums FILE   # also against the Hub dataset's SHA256SUMS

It does not import the importers or Trackio. It opens each project's SQLite file read-only (tables
`configs` and `metrics`, the schema in Trackio's storage_schema docs), re-reads the source files with its
own readers, and compares:
- values: every (run, step, metric) in the sources is stored, with an identical float, and nothing else
  is stored; each step of a run is stored once;
- configs: the settings fields of every run, and its `source` / `source_commit` (each source file is
  tracked by git and its bytes equal `git show <source_commit>:<path>`);
- privacy: no config string holds an absolute path, the local user or host name, and Trackio's
  provenance keys (_Code, _Environment, _Job) and `_Username` are absent or empty.
Exit status 1 on any mismatch.
"""

import argparse
import ast
import csv
import getpass
import json
import math
import os
import pathlib
import re
import socket
import sqlite3
import subprocess
import sys

DASHBOARD = pathlib.Path(__file__).resolve().parent
REPO = DASHBOARD.parent
PROJECTS = {"2605.27946": "2605_27946-sgprop", "2605.05755": "2605_05755-icrl",
            "2605.25267": "2605_25267-qbarrier", "2509.23209": "2509_23209-cvicrl",
            "2508.18741": "2508_18741-softbrm", "2603.20103": "2603_20103-fb"}
DEFAULT = ["2605.27946", "2605.05755", "2605.25267", "2509.23209", "2508.18741"]


def rd(rel):
    return (REPO / rel).read_text()


# ---------- expected values from the sources: {run: {"config": {...}, "values": {(step, metric): v}}} ----


def exp_sgprop():
    p = "papers/2605.27946-synthetic-gradients-bandit"
    tree = ast.parse(rd(f"{p}/modal_app.py"))
    consts = {n.targets[0].id: n.value.value for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and isinstance(n.value, ast.Constant)}
    lead = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "lead_policy_lr")
    names = [a.arg for a in lead.args.args]
    lead_plr = lead.args.defaults[names.index("policy_lr") - (len(names) - len(lead.args.defaults))].value
    plr = {"seeds": float(consts["POLICY_LR"]), "table4": float(consts["POLICY_LR"]),
           "lead_policy_lr": float(lead_plr)}
    hw_text = {"cpu2": "Modal CPU, 1 core, 2 threads", "t4": "Modal T4 GPU"}
    out = {}
    for sweep, csv_rel in (("seeds_cpu2", "seeds_cpu2/analysis/runs_long.csv"),
                           ("table4_t4", "table4_t4/ours/results/analysis/all_runs_long.csv"),
                           ("seeds_cpu2_plr3e-3", "seeds_cpu2_plr3e-3/analysis/runs_long.csv")):
        logs = sorted((REPO / p / "logs/modal").glob(f"{sweep}_2026-*.log"))
        assert len(logs) == 1, logs
        entry = logs[0].read_text().split("\n", 1)[0].split("] ", 1)[1].split(":", 1)[0]
        hw = {(j["variant"], j["sg_lr"], j["seed"]): j["hw"]
              for j in map(json.loads, open(REPO / p / f"results/modal/{sweep}_runs.jsonl"))}
        with open(REPO / p / "results/modal" / csv_rel) as f:
            for row in csv.DictReader(f):
                v, lr, s = row["variant"], row["sg_lr"], int(row["seed"])
                name = "/".join([sweep, v] + ([] if v == "backprop" else [lr]) + [f"s{s:02d}"])
                run = out.setdefault(name, {"config": {"sweep": sweep, "variant": v, "sg_lr": lr,
                                                       "policy_lr": plr[entry], "seed": s,
                                                       "hardware": hw_text[hw[(v, lr, s)]]},
                                            "values": {}})
                run["values"][(int(row["step"]), "eval/reward")] = float(row["reward"])
                run["values"][(int(row["step"]), "eval/grad_mse")] = float(row["mse"])
    return out


def exp_icrl():
    p = "papers/2605.05755-icrl-transformer-theory"
    ours = json.loads(rd(f"{p}/results/ours.json"))
    out = {}
    for key, block in ours.items():
        algo, seed = key.split("/seed")
        vals = {}
        for line in rd(f"{p}/logs/train_{algo}_seed{seed}.log").splitlines():
            parts = line.split()
            if len(parts) == 3 and parts[1].startswith("K=") and parts[2].startswith("loss="):
                vals[(int(parts[1][2:].split("/")[0]), "train/loss")] = float(parts[2][5:])
        for k in ("100", "500", "1000", "5000"):
            vals[(int(k), "cosine/P12")] = block[k]["cosine_P12"]
            vals[(int(k), "cosine/V21")] = block[k]["cosine_V21"]
        h = block["heldout"]
        vals.update({(5000, "heldout/transformer_return"): h["tf_returns"],
                     (5000, "heldout/teacher_return"): h["teacher_returns"],
                     (5000, "heldout/oracle_return"): h["oracle_returns"],
                     (5000, "heldout/random_return"): h["random_returns"]})
        out[key] = {"config": {"algorithm": {"sarsa": "SARSA", "ac": "actor-critic"}[algo], "seed": int(seed)},
                    "values": vals}
    return out


def exp_qbarrier():
    # the README's own extraction: grep -a -o 'Average Return : [0-9.]*' <log>
    p = "papers/2605.25267-q-barrier-safe-icrl"
    out = {}
    for method, stem in (("SCARED", "scared"), ("SCARED+Q-Barrier", "shield")):
        log = f"{p}/logs/train_{stem}_seed42_modal.log"
        hits = subprocess.run(["grep", "-a", "-o", "Average Return : [0-9.]*", log], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.split("\n")
        vals = [float(h.rsplit(" ", 1)[1]) for h in hits if h]
        out[f"{method}/seed42"] = {"config": {"method": method, "use_shield": stem == "shield", "seed": 42,
                                              "epochs_trained": 130},
                                   "values": {(10 * (i + 1), "val/average_return"): v for i, v in enumerate(vals)}}
    return out


def exp_cvicrl(sha256sums=None):
    p = "papers/2509.23209-cv-icrl"
    readme = rd(f"{p}/README.md")
    out = {}
    shas = {}  # (training seed, task) -> checkpoint sha256 named by that seed's evaluation files
    for tseed, prefix in ((0, ""), (1, "seed1/")):  # seed 0 keeps its names of 3 Dec; seed 1 is prefixed
        for env_dir in sorted((REPO / p / f"results/train/seed{tseed}").iterdir()):
            task = env_dir.name.split("-")[1]
            metrics = json.loads((env_dir / "metrics.json").read_text())
            # cross-check: the JSON lines of the training log hold the same numbers
            log_rows = [json.loads(line)
                        for line in rd(f"{p}/logs/train/seed{tseed}_{env_dir.name}.log").splitlines()
                        if line.startswith("{")]
            assert log_rows == metrics, f"{env_dir.name}: metrics.json differs from the training log"
            manifest = json.loads((env_dir / "run_manifest.json").read_text())["args"]
            assert manifest["seed"] == tseed, f"{env_dir}: run_manifest.json names seed {manifest['seed']}"
            vals = {}
            for m in metrics:
                vals[(m["epoch"], "train/loss_per_token")] = m["train_loss_per_token"]
                vals[(m["epoch"], "train/val_loss_per_token")] = m["val_loss_per_token"]
            out[f"{prefix}train/{task}"] = {"config": {"kind": "train", "task": task, "seed": tseed, "epochs": 15,
                                                       "batch_size": manifest["batch_size"], "lr": manifest["lr"],
                                                       "training_seed": tseed, "_Group": f"{prefix}train"},
                                            "values": vals}
        for env_dir in sorted((REPO / p / f"results/eval/seed{tseed}").iterdir()):
            task = env_dir.name.split("-")[1]
            for f in sorted(env_dir.glob("*.json")):
                if f.name.endswith(".preset.json"):
                    continue
                d = json.loads(f.read_text())
                sha = d["checkpoint_sha256"]
                assert shas.setdefault((tseed, task), sha) == sha, f"{f}: another checkpoint than its folder's"
                arm = "frozen_final" if f.stem == "frozen_final" else f.stem.split("_ts")[0]
                ts = d["args"]["torch_seed"]
                group = f"{prefix}eval/{task}/{arm}/ts{ts}"
                for s in d["per_stream"]:
                    name = f"{group}/stream{s['stream_index']:02d}"
                    out[name] = {"config": {"kind": "eval", "task": task, "arm": arm, "torch_seed": ts,
                                            "stream": s["stream_index"], "env_seed": s["seed"],
                                            "in_table11": f.stem in ("normal", "zero", "frozen"),
                                            "checkpoint": f"epoch 15, sha256 {sha[:12]}",
                                            "training_seed": tseed, "_Group": group},
                                 "values": {(j, "eval/episode_return"): r
                                            for j, r in enumerate(s["episode_returns"])}}
    # each seed's evaluation files name that seed's checkpoint: four distinct hashes, each one where the
    # paper README lists it (first 8 hex digits, in the Results text of that seed) ...
    assert len(shas) == len(set(shas.values())) == 4, shas
    results = readme[readme.index("\n## Results\n"):readme.index("\n## Verdict\n")]
    second = results.index("### Second training seed (seed 1)")
    pat = r"SimpleCrossingS9N3 `([0-9a-f]{8})…`,\s+BlockedUnlockPickup `([0-9a-f]{8})…`; the same checkpoint in every arm"
    listed = re.findall(pat, results[:second]) + re.findall(pat, results[second:])
    assert len(re.findall(pat, results[:second])) == 1 and len(listed) == 2, \
        f"expected one checkpoint line for seed 0 and one for seed 1 in the README's Results, found {listed}"
    for tseed, (sc, bup) in enumerate(listed):
        for task, short in (("SimpleCrossingS9N3", sc), ("BlockedUnlockPickup", bup)):
            assert shas[(tseed, task)].startswith(short), f"seed {tseed} {task}: README lists {short}"
    note = "checkpoints of the evaluation files: 4 distinct, each as listed for its seed in the paper README"
    # ... and, when the file is given, the full hashes of checkpoints/SHA256SUMS of the Hub dataset
    if sha256sums:
        sums = {}
        for line in pathlib.Path(sha256sums).read_text().splitlines():
            digest, path = line.split()
            _, seed_dir, env, fname = path.split("/")
            assert fname == "epoch_15.pt", path
            sums[(int(seed_dir.removeprefix("seed")), env.split("-")[1])] = digest
        assert sums == shas, f"SHA256SUMS {sums} != evaluation files {shas}"
        note += "; equal to the 4 full hashes of the Hub dataset's checkpoints/SHA256SUMS"
    print(f"2509.23209: {note}")
    return out


def exp_softbrm():
    p = "papers/2508.18741-soft-brm-statistical-complexity"
    out = {}
    with open(REPO / p / "results/figures/rate_check.csv") as f:
        rate = [r for r in csv.DictReader(f) if r["panel"] == "n_x_msbe"]
    for seed in (0, 1):
        summary = json.loads(rd(f"{p}/results/seed{seed}/summary.json"))
        for data, by_h in summary.items():
            for h, s in by_h.items():
                vals = {}
                for n, mean, se, orc in zip(s["n"], s["msbe_mean"], s["msbe_se"], s["oracle_mean"], strict=True):
                    vals.update({(n, "excess_msbe/sgda_mean"): mean, (n, "excess_msbe/sgda_se"): se,
                                 (n, "excess_msbe/exact_minimizer_mean"): orc,
                                 (n, "n_x_excess_msbe/sgda"): n * mean, (n, "n_x_excess_msbe/sgda_se"): n * se,
                                 (n, "n_x_excess_msbe/exact_minimizer"): n * orc})
                out[f"seed{seed}/{data}/H{h}"] = {"config": {"seed_set": seed, "data": data, "width_H": int(h),
                                                             "T": 40000}, "values": vals}
        # cross-check: the plotted n x MSBE (6 significant digits) agrees with n * msbe_mean
        for r in rate:
            if r["series"] == f"seed{seed}" and r["T"] == "40000":
                got = out[f"seed{seed}/iid/H{r['H']}"]["values"][(int(r["n"]), "n_x_excess_msbe/sgda")]
                assert math.isclose(got, float(r["value"]), rel_tol=5e-6), (r, got)
    out["seed1/iid/H16/T80000"] = {
        "config": {"seed_set": 1, "data": "iid", "width_H": 16, "T": 80000},
        "values": {(int(r["n"]), m): float(r[c]) for r in rate if r["series"] == "seed1_T80000"
                   for m, c in (("n_x_excess_msbe/sgda", "value"), ("n_x_excess_msbe/sgda_se", "se"))}}
    return out


def exp_fb(validation_root=None):
    import numpy as np

    p = "papers/2603.20103-fb-spectral-alignment"
    out = {}
    with open(REPO / p / "results/per_seed.csv") as f:
        for r in csv.DictReader(f):
            name = f"k{r['k']}/gamma{r['gamma']}/d{r['d']}/seed{r['seed']}"
            vals = {(int(r["selected_step"]), "test/return_model_top_1"): float(r["return_top1"]),
                    (1_000_000, "test/return_last"): float(r["return_last"])}
            if validation_root:
                stamp = r["run_dir"].rstrip("/").split("/")[-1]
                (npz,) = pathlib.Path(validation_root).rglob(f"{stamp}/evaluations.npz")
                z = np.load(npz)
                for t, rets in zip(z["timesteps"], z["returns"], strict=True):
                    vals[(int(t), "val/mean_return")] = float(np.mean(rets))
            out[name] = {"config": {"sweep_group": r["group"], "k": int(r["k"]), "gamma": float(r["gamma"]),
                                    "d": int(r["d"]), "seed": int(r["seed"]),
                                    "selected_step": int(r["selected_step"])}, "values": vals}
    return out


EXPECTED = {"2605.27946": exp_sgprop, "2605.05755": exp_icrl, "2605.25267": exp_qbarrier,
            "2509.23209": exp_cvicrl, "2508.18741": exp_softbrm, "2603.20103": exp_fb}


# ---------- stored values -------------------------------------------------------------------------


def read_store(db_path):
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    configs, values, problems = {}, {}, []
    for name, cfg in db.execute("SELECT run_name, config FROM configs"):
        if name in configs:
            problems.append(f"run name {name} appears twice")
        configs[name] = json.loads(cfg)
    seen = set()
    for name, step, payload in db.execute("SELECT run_name, step, metrics FROM metrics"):
        if (name, step) in seen:
            problems.append(f"{name}: step {step} stored twice")
        seen.add((name, step))
        for metric, v in json.loads(payload).items():
            values.setdefault(name, {})[(step, metric)] = v
    db.close()
    return configs, values, problems


def check_sources(cfg, cache):
    """Each source file is tracked and identical to its blob at source_commit."""
    key = (cfg.get("source"), cfg.get("source_commit"))
    if key in cache:
        return cache[key]
    bad = []
    commit = cfg.get("source_commit", "")
    for rel in (s.strip() for s in cfg.get("source", "").split(";")):
        if rel.startswith("hf://"):  # a Hub file must name a commit: hf://datasets/<owner>/<name>@<sha>/<path>
            if not re.match(r"hf://datasets/[^/]+/[^/@]+@[0-9a-f]{40}/", rel):
                bad.append(f"{rel}: Hub source without a pinned commit")
            continue
        blob = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=REPO, capture_output=True)
        if blob.returncode != 0:
            bad.append(f"{rel}: not in commit {commit}")
        elif blob.stdout != (REPO / rel).read_bytes():
            bad.append(f"{rel}: differs from commit {commit}")
    cache[key] = bad
    return bad


def privacy_problems(configs):
    user, host = getpass.getuser(), socket.gethostname().split(".")[0]
    bad = []

    def strings(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for k, v in x.items():
                yield str(k)
                yield from strings(v)
        elif isinstance(x, list):
            for v in x:
                yield from strings(v)

    for name, cfg in configs.items():
        for key in ("_Code", "_Environment", "_Job"):
            if key in cfg:
                bad.append(f"{name}: provenance key {key} present")
        if cfg.get("_Username"):
            bad.append(f"{name}: _Username is set")
        for s in strings(cfg):
            if re.search(r"(^|[\s'\"=])/(home|Users|root|tmp|mnt|opt|var|data)\b", s) or "~/" in s:
                bad.append(f"{name}: absolute path in config: {s[:60]}")
            if len(user) >= 3 and user in s:
                bad.append(f"{name}: local user name in config")
            if len(host) >= 3 and host in s:
                bad.append(f"{name}: host name in config")
    return bad


def check_project(paper, trackio_dir, validation_root=None, sha256sums=None):
    project = PROJECTS[paper]
    db_path = pathlib.Path(trackio_dir) / f"{project}.db"
    if not db_path.exists():
        print(f"{paper}: {project}.db not found")
        return False
    if paper == "2603.20103":
        expected = EXPECTED[paper](validation_root)
    elif paper == "2509.23209":
        expected = EXPECTED[paper](sha256sums)
    else:
        expected = EXPECTED[paper]()
    configs, stored, problems = read_store(db_path)
    n_exp = sum(len(r["values"]) for r in expected.values())
    n_sto = sum(len(v) for v in stored.values())
    missing_runs = sorted(set(expected) - set(configs))
    extra_runs = sorted(set(configs) - set(expected))
    problems += [f"run missing from the store: {r}" for r in missing_runs[:5]]
    problems += [f"run not in the sources: {r}" for r in extra_runs[:5]]
    n_equal = n_missing = n_extra = n_diff = cfg_ok = 0
    max_diff = 0.0
    cache = {}
    sources = set()
    for name, exp in expected.items():
        cfg = configs.get(name, {})
        cfg_bad = [k for k, v in exp["config"].items() if cfg.get(k) != v]
        cfg_bad += [f"paper={cfg.get('paper')}"] if cfg.get("paper") != paper else []
        src_bad = check_sources(cfg, cache) if cfg else ["no config"]
        sources.update(s.strip() for s in cfg.get("source", "").split(";") if s.strip())
        if cfg_bad or src_bad:
            problems.append(f"{name}: config {cfg_bad} sources {src_bad}")
        else:
            cfg_ok += 1
        got = stored.get(name, {})
        for key, v in exp["values"].items():
            if key not in got:
                n_missing += 1
                if n_missing <= 5:
                    problems.append(f"{name}: {key} missing from the store")
            elif got[key] == v and type(got[key]) in (float, int):
                n_equal += 1
            else:
                n_diff += 1
                max_diff = max(max_diff, abs(got[key] - v)) if isinstance(got[key], (int, float)) else math.inf
                if n_diff <= 5:
                    problems.append(f"{name}: {key} stored {got[key]!r}, source {v!r}")
        for key in set(got) - set(exp["values"]):
            n_extra += 1
            if n_extra <= 5:
                problems.append(f"{name}: {key} stored but not in the sources")
    priv = privacy_problems(configs)
    problems += priv[:5]
    ok = not problems
    print(f"{paper}: project {project}: {len(configs)} runs stored, {len(expected)} in the sources; "
          f"values: {n_sto} stored, {n_exp} in the sources, {n_equal} identical, {n_diff} different "
          f"(max |diff| {max_diff:g}), {n_missing} missing, {n_extra} extra; configs {cfg_ok}/{len(expected)} "
          f"match; {len(sources)} source files unchanged since their source_commit: "
          f"{'yes' if not any(cache.values()) else 'NO'}; privacy scan: {len(priv)} problems "
          f"-> {'OK' if ok else 'MISMATCH'}")
    for line in problems[:20]:
        print(f"  ! {line}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("papers", nargs="*")
    ap.add_argument("--trackio-dir", default=os.environ.get("TRACKIO_DIR") or str(DASHBOARD / "local" / "trackio"))
    ap.add_argument("--validation-root")
    ap.add_argument("--sha256sums", help="2509.23209 only: checkpoints/SHA256SUMS downloaded from the Hub dataset; "
                                         "the evaluation files' checkpoint hashes must equal it")
    args = ap.parse_args()
    papers = args.papers or DEFAULT
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO, capture_output=True,
                            text=True).stdout.strip()
    print(f"check_dashboard.py at repo commit {commit}; storage: "
          f"{os.path.relpath(args.trackio_dir, REPO) if str(args.trackio_dir).startswith(str(REPO)) else '<outside the repo>'}")
    results = [check_project(p, args.trackio_dir, args.validation_root, args.sha256sums) for p in papers]
    print(f"RESULT: {'all values match' if all(results) else 'MISMATCH'} ({sum(results)}/{len(results)} projects)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
