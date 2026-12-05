"""Assemble the Hub model folder of the GRPO run on the construction environment (nothing is uploaded here).

    python3 rl_env/hub/stage_model.py [--run local/rlenv-train/grpo-4b-L1] [--out local/rlenv-hub/model]

Layout:
  README.md                      rl_env/hub/model_card.md
  adapter_config.json,           the evaluated LoRA adapter (checkpoint-200)
  adapter_model.safetensors
  checkpoint-<N>/                the adapters saved every 25 steps (adapter files and trainer_state.json only;
                                 no optimizer state)
  run_config.json                the run's arguments and GRPO configuration
  training_curve.json, .png      per-step reward statistics (rl_env/results/)
  LICENSE                        Apache-2.0 notice of the base model; the project's code is MIT

adapter_config.json is written with `base_model_name_or_path` set to the Hub id of the base model (the run loaded it
from a local snapshot) and `revision` set to the pinned commit. The script refuses to stage while rl_env/ has
uncommitted changes or the card still has a TO FILL marker, then runs the secrets check over the staged folder.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
PAPER = RL_ENV.parent
REPO = PAPER.parents[1]
EVALUATED = 200
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

LICENSE = """The LoRA adapters in this repository were trained from Qwen/Qwen3-4B-Instruct-2507
(revision cdbee75f17c01a7cc42f958dc650907174af0554), which is released under the Apache License, Version 2.0:
https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/LICENSE
The adapters are distributed under the same Apache License, Version 2.0.

The training environment and scripts (https://github.com/goodboychan/hf-neurips-repro,
papers/2605.05755-icrl-transformer-theory/rl_env/) are MIT-licensed.
"""


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def copy_adapter(src, dest, repo_id, revision):
    dest.mkdir(parents=True, exist_ok=True)
    for f in ADAPTER_FILES:
        if not (src / f).is_file():
            sys.exit(f"missing {f} in {src.name}")
    shutil.copyfile(src / "adapter_model.safetensors", dest / "adapter_model.safetensors")
    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = repo_id
    cfg["revision"] = revision
    (dest / "adapter_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=PAPER / "local" / "rlenv-train" / "grpo-4b-L1")
    ap.add_argument("--out", type=Path, default=PAPER / "local" / "rlenv-hub" / "model")
    ap.add_argument("--draft", action="store_true", help="stage even with an unfilled card (not for upload)")
    args = ap.parse_args()
    rel = RL_ENV.relative_to(REPO).as_posix()
    if git("status", "--porcelain", "--", rel).strip():
        sys.exit("rl_env/ has uncommitted changes; commit them first")
    card = (RL_ENV / "hub" / "model_card.md").read_text()
    if "TO FILL" in card and not args.draft:
        sys.exit("the model card still has a TO FILL section (use --draft to stage anyway, for a look only)")
    run = args.run.resolve()
    rc = json.loads((run / "run_config.json").read_text())
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    ckpts = sorted((p for p in run.glob("checkpoint-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[1]))
    steps = [int(p.name.split("-")[1]) for p in ckpts]
    if EVALUATED not in steps:
        sys.exit(f"checkpoint-{EVALUATED} not found (have {steps})")
    for p in ckpts:
        copy_adapter(p, out / p.name, rc["repo"], rc["revision"])
        state = json.loads((p / "trainer_state.json").read_text())
        state.pop("best_model_checkpoint", None)
        (out / p.name / "trainer_state.json").write_text(json.dumps(state, indent=1) + "\n")
    copy_adapter(run / f"checkpoint-{EVALUATED}", out, rc["repo"], rc["revision"])
    rc["args"]["out"] = rc["grpo_config"]["output_dir"] = "grpo-4b-L1"
    (out / "run_config.json").write_text(json.dumps(rc, indent=1) + "\n")
    for suffix in (".json", ".png"):
        shutil.copyfile(RL_ENV / "results" / f"training_curve{suffix}", out / f"training_curve{suffix}")
    (out / "README.md").write_text(card)
    (out / "LICENSE").write_text(LICENSE)

    n_files = sum(1 for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"staged {n_files} files ({size / 1e6:.1f} MB) from HEAD {git('rev-parse', '--short', 'HEAD').strip()} in "
          f"{out.relative_to(PAPER)}: checkpoints {steps}; root adapter = checkpoint-{EVALUATED}")
    check = subprocess.run([sys.executable, "-I", "-B", str(RL_ENV / "tools" / "secrets_check.py"), str(out)],
                           capture_output=True, text=True)
    print(check.stdout.strip().splitlines()[0] if check.stdout else check.stderr)
    sys.exit(check.returncode)


if __name__ == "__main__":
    main()
