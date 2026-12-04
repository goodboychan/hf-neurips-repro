"""Assemble the Hub dataset folder of the construction environment (nothing is uploaded here).

    python3 rl_env/hub/stage.py [--out local/rlenv-hub/dataset]

Layout (Harbor's git-registry layout, as the 2605.05755 Harbor dataset uses: `harbor run --repo <dataset> -d
icrl-construct-2605.05755@1.0`):
  README.md        rl_env/hub/dataset_card.md
  LICENSE          the repository's MIT licence, with the author-code notice appended
  registry.json    dataset icrl-construct-2605.05755, version 1.0: the 258 held-out tasks (the paper's two included)
  tasks/           the 258 Harbor tasks at instruction level L0, built afresh by harbor/build_tasks.py
  rl_env/          every file of rl_env/ that git tracks at HEAD (`git archive`), so the Hub holds what the
                   repository holds: verifier, variant generator and split, template, sandbox, baselines,
                   validation runs, training and evaluation scripts, logs and results
The script refuses to stage while rl_env/ has uncommitted changes. It then runs the secrets check over the staged
folder and prints the SHA-256 of every verifier_core.py in it (all must be the same file).
"""

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
PAPER = RL_ENV.parent
REPO = PAPER.parents[1]
sys.path[:0] = [str(RL_ENV / "harbor"), str(RL_ENV / "tools")]
import build_tasks  # noqa: E402

AUTHOR_NOTICE = """
---------------------------------------------------------------------------------------------------------------
The paper-protocol prompts of the paper's two variants (rl_env/variants/paper_prompts/, tasks/*paper*/tests/)
were generated with the authors' code of arXiv 2605.05755 at commit e9ad857a9603f89f69fa47a40bae45d4cc4757db,
which carries this licence:

MIT License

Copyright (c) 2026 Haodong Liang
"""


def git(*args, binary=False):
    out = subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True)
    return out.stdout if binary else out.stdout.decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PAPER / "local" / "rlenv-hub" / "dataset")
    ap.add_argument("--draft", action="store_true", help="stage even with an unfilled card (not for upload)")
    args = ap.parse_args()
    rel = RL_ENV.relative_to(REPO).as_posix()
    dirty = git("status", "--porcelain", "--", rel).strip()
    if dirty:
        sys.exit(f"rl_env/ has uncommitted changes; commit them first:\n{dirty}")
    head = git("rev-parse", "--short", "HEAD").strip()
    out = args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # rl_env/ as committed
    tar = tarfile.open(fileobj=io.BytesIO(git("archive", "HEAD", rel, binary=True)))
    for m in tar.getmembers():
        if m.isfile():
            dest = out / "rl_env" / Path(m.name).relative_to(rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tar.extractfile(m).read())

    # tasks and registry, built afresh from the committed builder
    rows = build_tasks.select(build_tasks.load_rows(), "heldout")
    names = [build_tasks.build(r, out / "tasks", "L0") for r in rows]
    (out / "registry.json").write_text(json.dumps(build_tasks.registry(names), indent=2) + "\n")

    card = (RL_ENV / "hub" / "dataset_card.md").read_text()
    if "TO FILL" in card and not args.draft:
        sys.exit("the dataset card still has a TO FILL section (use --draft to stage anyway, for a look only)")
    (out / "README.md").write_text(card)
    (out / "LICENSE").write_text((REPO / "LICENSE").read_text() + AUTHOR_NOTICE)

    shas = {hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob("verifier_core.py")}
    n_files = sum(1 for p in out.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"staged {n_files} files ({size / 1e6:.1f} MB) from HEAD {head} in {out.relative_to(PAPER)}: "
          f"{len(names)} tasks; verifier_core.py SHA-256 {', '.join(s[:16] for s in shas)}")
    assert len(shas) == 1, "more than one verifier_core.py"
    check = subprocess.run([sys.executable, "-I", "-B", str(RL_ENV / "tools" / "secrets_check.py"), str(out)],
                           capture_output=True, text=True)
    print(check.stdout.strip().splitlines()[0] if check.stdout else check.stderr)
    sys.exit(check.returncode)


if __name__ == "__main__":
    main()
