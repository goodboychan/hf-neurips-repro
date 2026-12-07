"""Upload the built Trackio projects to the dashboard Space. Run it only after the user's OK.

  python dashboard/deploy.py                 # the five projects of dashboard/build.py
  python dashboard/deploy.py 2603.20103      # add one project later (dashboard/add_paper.sh)
  python dashboard/deploy.py --card-only     # only write the Space card; no project is uploaded

Replacing a project that is already on the Space (2509.23209 on 8 Dec, when training seed 1 was added):
the file in the bucket is replaced, but the running Space kept serving the old one, so Trackio's wait for
the new runs timed out after 180 s and this script stopped before the card. The Space showed the new file
after a restart (`HfApi().restart_space`); the card was then written with --card-only.

Per project it calls `trackio.sync(project, space_id=SPACE, sdk="gradio")` with Trackio 0.46's default
storage: the SQLite file goes to the HF Bucket `<space id>-bucket` (Trackio's default name; Hub datasets
as storage are deprecated in 0.46), which the Space mounts at /data. The first call creates the bucket
and the Space (Trackio's app.py, requirements `trackio[spaces,mcp]==0.46.0`) and waits until the Space
runs and shows the project's runs. Then it writes the Space card (dashboard/space/README.md, with Trackio's
own front-matter keys kept) and prints the Space commit and the bucket files.

Trackio's Space deploy also stores the uploader's token as the Space secret HF_TOKEN. The dashboard
only reads (writes from the UI need a login with write access to the Space), so this script skips that
secret unless --keep-token is given.
"""

import argparse
import hashlib
import os
import pathlib
import sys

from common import DEFAULT_TRACKIO_DIR

SPACE = "Neurips-2026-MLIntern-Repro/neurips26-repro-trackio"
PROJECTS = {"2605.27946": "2605_27946-sgprop", "2605.05755": "2605_05755-icrl",
            "2605.25267": "2605_25267-qbarrier", "2509.23209": "2509_23209-cvicrl",
            "2508.18741": "2508_18741-softbrm", "2603.20103": "2603_20103-fb"}
DEFAULT = ["2605.27946", "2605.05755", "2605.25267", "2509.23209", "2508.18741"]
CARD = pathlib.Path(__file__).resolve().parent / "space" / "README.md"


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def write_card(api, space, papers_on_space):
    import yaml

    current = api.hf_hub_download(space, "README.md", repo_type="space")
    text = pathlib.Path(current).read_text()
    front = yaml.safe_load(text.split("---", 2)[1]) if text.startswith("---") else {}
    body = CARD.read_text()
    ours = yaml.safe_load(body.split("---", 2)[1])
    tags = list(dict.fromkeys((front.get("tags") or []) + ours.pop("tags") +
                              [f"paper-{p}" for p in papers_on_space]))
    front.update(ours)
    front["tags"] = tags
    new = "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True) + "---" + body.split("---", 2)[2]
    if new != text:
        info = api.upload_file(path_or_fileobj=new.encode(), path_in_repo="README.md", repo_id=space,
                               repo_type="space", commit_message="Space card: license, tags, projects")
        print(f"card updated: commit {info.oid}")
    else:
        print("card unchanged")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("papers", nargs="*")
    ap.add_argument("--space", default=SPACE)
    ap.add_argument("--card-only", action="store_true", help="write the Space card only; upload no project")
    ap.add_argument("--keep-token", action="store_true", help="let Trackio store HF_TOKEN as a Space secret")
    args = ap.parse_args()
    papers = [] if args.card_only else (args.papers or DEFAULT)
    os.environ["TRACKIO_DIR"] = str(DEFAULT_TRACKIO_DIR)
    os.environ["TRACKIO_RECORD_PROVENANCE"] = "0"
    import huggingface_hub
    import trackio

    if not args.keep_token:
        original = huggingface_hub.add_space_secret

        def add_space_secret(repo_id, key, value, *a, **kw):
            if key == "HF_TOKEN":
                print("* skipped: storing the uploader's token as the Space secret HF_TOKEN")
                return None
            return original(repo_id, key, value, *a, **kw)

        huggingface_hub.add_space_secret = add_space_secret

    api = huggingface_hub.HfApi()
    for paper in papers:
        project = PROJECTS[paper]
        db = DEFAULT_TRACKIO_DIR / f"{project}.db"
        if not db.exists():
            sys.exit(f"{project}.db not built: run python dashboard/build.py {paper} first")
        print(f"{paper}: syncing {project} ({db.stat().st_size} bytes, sha256 {sha256(db)})")
        trackio.sync(project=project, space_id=args.space, sdk="gradio", force=True)
    variables = api.get_space_variables(args.space)
    bucket = getattr(variables.get("TRACKIO_BUCKET_ID"), "value", None)
    print(f"bucket {bucket}")
    on_space = []
    for item in api.list_bucket_tree(bucket, recursive=True) if bucket else []:
        if getattr(item, "size", None) is not None:
            print(f"  {item.path}  {item.size} bytes")
            name = pathlib.PurePosixPath(item.path).name
            on_space += [p for p, proj in PROJECTS.items() if name == f"{proj}.db"]
    write_card(api, args.space, sorted(on_space))
    info = api.space_info(args.space)
    print(f"space {args.space}: commit {info.sha}, sdk {info.sdk}")


if __name__ == "__main__":
    main()
