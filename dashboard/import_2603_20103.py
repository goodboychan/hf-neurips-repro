"""2603.20103 (FB spectral alignment): one run per training run (setting x seed). Not in the dashboard
yet: its runs are still going. Add it, once groups B and C are committed, with dashboard/add_paper.sh
(dashboard/README.md, "Adding 2603.20103 later").

Sources:
- papers/2603.20103-fb-spectral-alignment/results/per_seed.csv (committed, written by scripts/analyze.py):
  group, k, gamma, d, seed, run_dir, test return of model_top_1.zip and of last_1000000.zip (50 episodes
  each), and selected_step (the training step of the model_top_1 checkpoint).
- Optional, the validation history: each run's evaluations.npz (20 episodes every 10k steps; arrays
  "timesteps" and "returns" [n_validations, 20]). *.npz files are not in git, so they must come from a
  Hub dataset at a pinned revision: download it to a folder and pass --validation-root <folder>
  --validation-ref <repo_id>@<revision>. A run's file is found as <...>/<last folder of run_dir>/evaluations.npz
  (the last folder is the run's unique time stamp and process id).

Run name: k<k>/gamma<gamma>/d<d>/seed<s>, group k<k>/gamma<gamma>/d<d>.
Metrics: test/return_model_top_1 (at step = selected_step), test/return_last (at step 1,000,000);
with the validation history, val/mean_return at every validation step (the mean of the 20 episode
returns, as the authors' code computes it for checkpoint selection).
"""

import csv
import pathlib

from common import RunSpec, Sources

PAPER = "2603.20103"
PROJECT = "2603_20103-fb"
P = "papers/2603.20103-fb-spectral-alignment"
TRAIN_STEPS = 1_000_000


def find_npz(root: pathlib.Path, run_dir: str) -> pathlib.Path:
    stamp = pathlib.PurePosixPath(run_dir).name
    hits = sorted(root.rglob(f"{stamp}/evaluations.npz"))
    if len(hits) != 1:
        raise SystemExit(f"expected one evaluations.npz for {run_dir} under the validation root, found {len(hits)}")
    return hits[0]


def build_runs(validation_root: str | None = None, validation_ref: str | None = None) -> list[RunSpec]:
    if validation_root and not validation_ref:
        raise SystemExit("--validation-root needs --validation-ref <repo_id>@<revision> (a pinned Hub revision)")
    runs = []
    src = Sources()
    rows = list(csv.DictReader(open(src.use(f"{P}/results/per_seed.csv"))))
    for r in rows:
        k, gamma, d, seed = int(r["k"]), r["gamma"], int(r["d"]), int(r["seed"])
        extra, npz = [], None
        if validation_root:
            npz = find_npz(pathlib.Path(validation_root), r["run_dir"])
            extra = [f"hf://datasets/{validation_ref}/{npz.relative_to(validation_root).as_posix()}"]
        run = RunSpec(name=f"k{k}/gamma{gamma}/d{d}/seed{seed}", group=f"k{k}/gamma{gamma}/d{d}",
                      config={"sweep_group": r["group"], "k": k, "gamma": float(gamma), "d": d, "seed": seed,
                              "selected_step": int(r["selected_step"]), "paper": PAPER,
                              **src.config(extra)})
        run.add(int(r["selected_step"]), "test/return_model_top_1", float(r["return_top1"]))
        run.add(TRAIN_STEPS, "test/return_last", float(r["return_last"]))
        if npz is not None:
            import numpy as np

            with np.load(npz) as z:
                for t, ret in zip(z["timesteps"], z["returns"], strict=True):
                    run.add(int(t), "val/mean_return", float(np.mean(ret)))
        runs.append(run)
    return runs


if __name__ == "__main__":
    from build import main
    main([PAPER])
