"""Build the Trackio projects from committed files (local storage only; nothing goes to the Hub).

  python dashboard/build.py                 # the five papers in the dashboard
  python dashboard/build.py 2605.27946      # one paper (its project is replaced)
  python dashboard/build.py 2603.20103 --validation-root DIR --validation-ref REPO@REV

Storage: dashboard/local/trackio (gitignored), or --trackio-dir / $TRACKIO_DIR.
"""

import argparse
import contextlib
import importlib
import io
import sys
import time

from common import setup_env

MODULES = {
    "2605.27946": "import_2605_27946",
    "2605.05755": "import_2605_05755",
    "2605.25267": "import_2605_25267",
    "2509.23209": "import_2509_23209",
    "2508.18741": "import_2508_18741",
    "2603.20103": "import_2603_20103",  # not in the default set: its runs are still going
}
DEFAULT = ["2605.27946", "2605.05755", "2605.25267", "2509.23209", "2508.18741"]


def main(default=None, argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("papers", nargs="*", help="arXiv ids (default: %s)" % " ".join(DEFAULT))
    ap.add_argument("--trackio-dir", help="Trackio storage folder (default dashboard/local/trackio)")
    ap.add_argument("--validation-root", help="2603.20103 only: folder with the evaluations.npz files")
    ap.add_argument("--validation-ref", help="2603.20103 only: <repo_id>@<revision> of that Hub dataset")
    args = ap.parse_args(argv)
    papers = args.papers or default or DEFAULT
    setup_env(args.trackio_dir)
    from common import log_project

    total = 0
    for paper in papers:
        mod = importlib.import_module(MODULES[paper])
        kwargs = {}
        if paper == "2603.20103":
            kwargs = {"validation_root": args.validation_root, "validation_ref": args.validation_ref}
        t0 = time.time()
        runs = mod.build_runs(**kwargs)
        chatter = io.StringIO()  # Trackio prints a banner (with the storage path) per run
        with contextlib.redirect_stdout(chatter):
            stats = log_project(mod.PROJECT, runs, command=f"python dashboard/build.py {paper}")
        metrics = sorted({m for r in runs for p in r.points.values() for m in p})
        print(f"{paper}: project {stats['project']}: {stats['runs']} runs, {stats['steps']} logged steps, "
              f"{stats['values']} values ({time.time() - t0:.0f} s)")
        print(f"  metrics: {', '.join(metrics)}")
        print(f"  first run: {runs[0].name}  config: {runs[0].config}")
        total += stats["values"]
    print(f"total: {total} values in {len(papers)} projects")


if __name__ == "__main__":
    sys.exit(main())
