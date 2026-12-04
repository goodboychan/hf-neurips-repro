"""Assemble the Hugging Face dataset folder (tasks/ and registry.json at its root).

    python3 harbor/tools/stage_hub.py OUT_DIR
Copies this harbor/ folder without caches and prepends the dataset-card front matter to README.md.
Upload OUT_DIR as the dataset Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-2605.05755.
"""

import shutil
import sys
from pathlib import Path

HARBOR = Path(__file__).resolve().parents[1]
FRONT_MATTER = """---
pretty_name: "In-context RL transformers, Table 1 for unseen seeds (Harbor RL environment, arXiv 2605.05755, tasks 1.1 and 1.2)"
license: mit
task_categories:
  - reinforcement-learning
tags:
  - rl-environment
  - harbor
  - reproduction
  - in-context-learning
  - neurips-2026
  - neurips2026-repro
  - paper-2605.05755
---

"""


def main():
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(HARBOR, out, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    readme = out / "README.md"
    readme.write_text(FRONT_MATTER + readme.read_text())
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    print(f"staged {len(files)} files in {out}")


if __name__ == "__main__":
    main()
