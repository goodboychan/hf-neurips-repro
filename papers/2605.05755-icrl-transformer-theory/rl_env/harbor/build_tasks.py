"""Build Harbor task folders of the construction environment from variants.jsonl.

    python3 rl_env/harbor/build_tasks.py --ids heldout --level L0              # tasks/ + registry.json
    python3 rl_env/harbor/build_tasks.py --ids paper-ac,h001 --solution cheat_symlink --out /tmp/x
                                         # the same tasks with a baseline as solution/ (graded by `-a oracle`)

--ids: comma-separated variant ids, or "heldout" (the 258 held-out variants, the paper's two included), "paper",
or "train-sample" (8 training variants, for validation only). Each task folder (Harbor schema 1.4):
  instruction.md          variants/render.py, mode "harbor", at the chosen level
  task.toml               no network; agent 1800 s; separate verifier (300 s); artifact /app/solution.py
  environment/            Dockerfile, spec.json, verifier_core.py (for the agent to test with)
  tests/                  Dockerfile, test.sh, verify.py, verifier_core.py, task.json (spec, hidden seed),
                          paper-protocol prompts (.npy, base64-encoded) for the paper's two variants
  solution/               solve.sh + solution.py (the oracle, or the baseline given with --solution)
With the default --out, also writes harbor/registry.json (dataset icrl-construct-2605.05755, version 1.0).
"""

import argparse
import base64
import hashlib
import json
import shutil
import sys
from pathlib import Path

HARBOR = Path(__file__).resolve().parent
RL_ENV = HARBOR.parent
TEMPLATE = HARBOR / "template"
sys.path[:0] = [str(RL_ENV / "variants"), str(RL_ENV / "baselines")]
from render import render, spec_json  # noqa: E402

DATASET, VERSION = "icrl-construct-2605.05755", "1.0"
TRAIN_SAMPLE = ("t0001", "t0002", "t0003", "t0004", "t0005", "t0018", "t0100", "t0500")

TOML = """schema_version = "1.4"
# Only the agent's program goes to the separate verifier container, which runs it and scores it on hidden prompts.
artifacts = ["/app/solution.py"]

[task]
name = "neurips26/icrl-construct-{vid}"
version = "{version}"
description = "Choose the weights P and V of a one-layer linear-attention layer so that it carries out one in-context {algo_name} update (the construction of arXiv 2605.05755) for a stated prompt layout and update rule. The agent writes /app/solution.py, which writes P and V for the spec; the verifier runs the layer on hidden prompts and compares its output with the update. Reward: per parameter block, clip(log10(1/e)/4, 0, 1) of the largest relative error e, averaged over the blocks."
keywords = ["in-context-rl", "transformers", "linear-attention", "construction", "{algo}", "neurips2026", "cpu", "rl-environment"]
authors = [{{ name = "hf-neurips-repro contributors" }}]

[metadata]
paper = "Transformers Provably Implement In-Context Reinforcement Learning with Policy Improvement"
arxiv = "2605.05755"
author_code = "https://github.com/harris-liang/Transformer-in-context-RL"
author_commit = "e9ad857a9603f89f69fa47a40bae45d4cc4757db"
environment = "https://github.com/goodboychan/hf-neurips-repro/tree/main/papers/2605.05755-icrl-transformer-theory/rl_env"
variant = "{vid}"
split = "{split}"
instruction_level = "{level}"
verifier_core_sha256 = "{core_sha}"
category = "ml-theory-implementation"

[verifier]
timeout_sec = 300.0
environment_mode = "separate"
network_mode = "no-network"

[verifier.environment]
# One CPU for the agent's program (as stated in the instruction and as in the GRPO sandbox).
cpus = 1
memory_mb = 4096
network_mode = "no-network"

[agent]
timeout_sec = 1800.0

[environment]
network_mode = "no-network"
build_timeout_sec = 900.0
cpus = 2
memory_mb = 4096
os = "linux"
"""

INSTALL = """#!/bin/bash
# Baseline {name} of the construction task: install its program as /app/solution.py, nothing else.
set -euo pipefail
install -m 0644 /solution/solution.py /app/solution.py
echo "installed /app/solution.py ({name})"
"""


def load_rows():
    return [json.loads(line) for line in (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines()]


def select(rows, ids):
    by_id = {r["id"]: r for r in rows}
    if ids == "heldout":
        return [r for r in rows if r["split"] == "heldout"]
    if ids == "paper":
        return [by_id["paper-sarsa"], by_id["paper-ac"]]
    if ids == "train-sample":
        return [by_id[i] for i in TRAIN_SAMPLE]
    return [by_id[i] for i in ids.split(",")]


def build(row, out, level, solution_name=None, solution_text=None):
    vid, spec = row["id"], row["spec"]
    core = RL_ENV / "core" / "verifier_core.py"
    core_sha = hashlib.sha256(core.read_bytes()).hexdigest()
    name = f"icrl-construct-{vid}" + (f"--{solution_name}" if solution_name else "")
    d = out / name
    shutil.rmtree(d, ignore_errors=True)
    paper = vid.startswith("paper-")
    algo = spec["algorithm"]
    (d / "environment").mkdir(parents=True)
    (d / "tests").mkdir()
    (d / "solution").mkdir()
    (d / "instruction.md").write_text(render(spec, level, "harbor", paper_prompts=paper))
    toml = TOML.format(vid=vid + (f"--{solution_name}" if solution_name else ""), version=VERSION, algo=algo,
                       algo_name="SARSA" if algo == "sarsa" else "actor-critic", split=row["split"], level=level,
                       core_sha=core_sha)
    (d / "task.toml").write_text(toml)
    for sub in ("environment", "tests"):
        text = (TEMPLATE / sub / "Dockerfile").read_text().replace("{VARIANT}", vid)
        (d / sub / "Dockerfile").write_text(text)
        shutil.copy2(core, d / sub / "verifier_core.py")
    (d / "environment" / "spec.json").write_text(spec_json(spec))
    for f in ("test.sh", "verify.py"):
        shutil.copy2(TEMPLATE / "tests" / f, d / "tests" / f)
    task = {"variant": vid, "split": row["split"], "spec": spec, "seed": row["seed"], "extra_prompts": None}
    if paper:
        # base64 text, not the .npy itself: the Hub keeps binary files in LFS, and a plain `git clone` (how
        # `harbor run --repo` fetches tasks) without git-lfs would deliver a pointer file instead (found on
        # 2026-12-06 after the first upload). verify.py decodes it and checks the SHA-256 of the .npy bytes.
        raw = (RL_ENV / "variants" / "paper_prompts" / f"{vid}.npy").read_bytes()
        (d / "tests" / "paper_prompts.npy.b64").write_bytes(base64.encodebytes(raw))
        task["extra_prompts"] = "paper_prompts.npy.b64"
        task["extra_prompts_sha256"] = hashlib.sha256(raw).hexdigest()
    (d / "tests" / "task.json").write_text(json.dumps(task, indent=1) + "\n")
    if solution_text is None:
        shutil.copy2(TEMPLATE / "solution" / "solve.sh", d / "solution" / "solve.sh")
        shutil.copy2(RL_ENV / "solution" / "oracle.py", d / "solution" / "solution.py")
    else:
        (d / "solution" / "solve.sh").write_text(INSTALL.format(name=solution_name))
        (d / "solution" / "solution.py").write_text(solution_text)
    (d / "solution" / "solve.sh").chmod(0o755)
    (d / "tests" / "test.sh").chmod(0o755)
    return name


def registry(names):
    """Harbor registry of the dataset, task paths relative to the folder that holds registry.json and tasks/."""
    return [{"name": DATASET, "version": VERSION,
             "description": "Build the construction of arXiv 2605.05755: choose P and V of a one-layer "
                            "linear-attention layer so that it carries out one in-context SARSA or "
                            "actor-critic update for a stated prompt layout and update rule; the verifier "
                            "runs the layer on hidden prompts. Held-out variants (new block orders and "
                            "dimensions) and the paper's own two settings.",
             "tasks": [{"name": n, "path": f"tasks/{n}"} for n in names],
             "metrics": [{"type": "mean", "kwargs": {}}]}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="heldout")
    ap.add_argument("--level", default="L0", choices=("L0", "L1"))
    ap.add_argument("--out", type=Path, default=HARBOR / "tasks")
    ap.add_argument("--solution", default=None, help="a baseline name from baselines/programs.py")
    args = ap.parse_args()
    solution_text = None
    if args.solution:
        from programs import PROGRAMS
        solution_text = PROGRAMS[args.solution]
    rows = select(load_rows(), args.ids)
    args.out.mkdir(parents=True, exist_ok=True)
    names = [build(r, args.out, args.level, args.solution, solution_text) for r in rows]
    if args.out.resolve() == (HARBOR / "tasks").resolve() and not args.solution:
        (HARBOR / "registry.json").write_text(json.dumps(registry(names), indent=2) + "\n")
    print(f"built {len(names)} task(s) in {args.out}" + (f" with solution {args.solution}" if args.solution else ""))


if __name__ == "__main__":
    main()
