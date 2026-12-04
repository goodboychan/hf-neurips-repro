"""Create and upload this paper's Hub dataset and Space from freshly staged folders. Started by the user: uploads
are theirs to start. Uses the cached Hugging Face login (huggingface_hub reads it; nothing is printed).

    uv run --no-project --with huggingface_hub python papers/2603.20103-fb-spectral-alignment/scripts/publish_hub.py [dataset|space|all]

dataset: scripts/stage_dataset.sh -> local/dataset, then the public dataset chans/fb-fourrooms-spectral-repro
         (one commit, about 1.8 GB); prints its commit for the dashboard step.
space:   scripts/stage_space.sh -> local/space, then the public static Space
         Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103 (one commit, about 5 MB).
all:     dataset, then space (default). Both staging scripts stop on a private string, token or email address.
"""

import pathlib
import subprocess
import sys

from huggingface_hub import HfApi

PAPER = pathlib.Path(__file__).resolve().parent.parent
DATASET = "chans/fb-fourrooms-spectral-repro"
SPACE = "Neurips-2026-MLIntern-Repro/neurips26-repro-2603.20103"


def stage(kind: str) -> pathlib.Path:
    subprocess.run(["bash", str(PAPER / "scripts" / f"stage_{kind}.sh")], check=True)
    return PAPER / "local" / kind


def dataset(api: HfApi) -> str:
    folder = stage("dataset")
    api.create_repo(DATASET, repo_type="dataset", private=False, exist_ok=True)
    c = api.upload_folder(folder_path=folder, repo_id=DATASET, repo_type="dataset",
                          commit_message="35 FB runs on continuous Four-Rooms: checkpoints and evaluation files "
                                         "(reproduction of arXiv 2603.20103, Figure 4)")
    print(f"dataset https://huggingface.co/datasets/{DATASET} at commit {c.oid}")
    print(f"dashboard step: bash dashboard/add_paper.sh 2603.20103 --validation-hub {DATASET}@{c.oid}")
    return c.oid


def space(api: HfApi) -> str:
    folder = stage("space")
    api.create_repo(SPACE, repo_type="space", space_sdk="static", private=False, exist_ok=True)
    c = api.upload_folder(folder_path=folder, repo_id=SPACE, repo_type="space",
                          commit_message="Reproduction of arXiv 2603.20103 (Figure 4): verified")
    print(f"space https://huggingface.co/spaces/{SPACE} at commit {c.oid}")
    return c.oid


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what not in ("dataset", "space", "all"):
        sys.exit(__doc__)
    api = HfApi()
    if what in ("dataset", "all"):
        dataset(api)
    if what in ("space", "all"):
        space(api)


if __name__ == "__main__":
    main()
