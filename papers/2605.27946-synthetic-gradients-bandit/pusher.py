"""Incremental pusher: uploads sweep results to the dataset repo as they appear.

Watches results/ (both the experiment root and ablations/mse/, where the
author's sweep script actually writes) and push_extra/. Logic:
- track last-SEEN (size, mtime) each pass, and last-PUSHED (size, mtime)
- upload a file when it is UNCHANGED for one full interval and differs from
  what was last pushed (so half-written logs are never pushed, and a file
  that grew after its first upload still gets re-pushed once it settles)
- small files therefore refresh every couple of minutes; run logs land once
  their run finishes
--once does a single forced pass (upload anything differing from pushed).
"""
import os
import sys
import time
from huggingface_hub import HfApi

REPO = os.environ.get("PUSH_REPO", "chans/sgprop-mnist-bandit-repro")
BASE = "/work/sgprop/exp-mnist-bandit"
# results can live at the experiment root OR under ablations/mse/ (the author's
# sweep script derives SWEEP_ROOT from SCRIPT_DIR, so it lands in the latter)
WATCH_DIRS = [os.path.join(BASE, "results"),
              os.path.join(BASE, "ablations", "mse", "results"),
              os.path.join(BASE, "push_extra")]
INTERVAL = int(os.environ.get("PUSH_INTERVAL", "120"))
MAX_FILE_MB = 60


def scan(seen, pushed, force=False):
    todo = []
    for watch in WATCH_DIRS:
        if not os.path.isdir(watch):
            continue
        for dirpath, _, files in os.walk(watch):
            for f in files:
                p = os.path.join(dirpath, f)
                try:
                    size, mt = os.path.getsize(p), os.path.getmtime(p)
                except OSError:
                    continue
                if size > MAX_FILE_MB * 1024 * 1024:
                    continue
                prev_seen = seen.get(p)
                seen[p] = (size, mt)
                if force:
                    if pushed.get(p) != (size, mt):
                        todo.append(p)
                elif prev_seen == (size, mt) and pushed.get(p) != (size, mt):
                    # unchanged for a full interval and not yet pushed
                    todo.append(p)
    return todo


def main():
    once = "--once" in sys.argv
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    seen, pushed = {}, {}
    while True:
        try:
            todo = scan(seen, pushed, force=once)
            for p in todo:
                rel = os.path.relpath(p, BASE)
                api.upload_file(
                    path_or_fileobj=p,
                    path_in_repo=rel,
                    repo_id=REPO,
                    repo_type="dataset",
                    commit_message=f"incremental: {rel}",
                )
                pushed[p] = (os.path.getsize(p), os.path.getmtime(p))
                print(f"synced {rel}", flush=True)
            if todo:
                print(f"pass done: {len(todo)} files", flush=True)
        except Exception as e:  # never die; next pass retries
            print("PUSH ERROR:", repr(e), flush=True)
        if once:
            return
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
