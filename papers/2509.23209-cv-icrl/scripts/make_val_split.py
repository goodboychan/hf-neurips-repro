"""Cut a validation stand-in from a released CV-ICRL MiniGrid training file.

The release has no validation histories, but train_cv_minigrid.py requires --val-data. This writes
the last N rows (default 1,000) of the training file, in the same pickle layout, to a new file. The
training file is not changed, so the validation loss of every run is IN-SAMPLE (these rows are also
trained on).

The file is unpickled with an allow-list of numpy reconstruction functions only, so a file that
tries to call anything else is rejected before any of it runs. Passing this check also tells us the
author loader (plain pickle.load on the same bytes) only rebuilds numpy arrays.

Usage: python -I scripts/make_val_split.py TRAIN_PKL OUT_PKL [--rows 1000]
Writes OUT_PKL and OUT_PKL.json (source sha256, rows taken, array shapes, small data summary).
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "bytearray"),
}


class NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")
        return super().find_class(module, name)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("train_pkl")
    p.add_argument("out_pkl")
    p.add_argument("--rows", type=int, default=1000)
    a = p.parse_args()
    out = Path(a.out_pkl)
    if out.exists():
        raise FileExistsError(out)
    with open(a.train_pkl, "rb") as f:
        data = NumpyOnlyUnpickler(f).load()
    if not isinstance(data, dict):
        raise TypeError(f"expected a dict, got {type(data)}")
    n = len(data["observations"])
    for key, value in data.items():
        if not isinstance(value, np.ndarray) or len(value) != n:
            raise ValueError(f"{key}: expected an array with {n} rows")
    val = {key: np.ascontiguousarray(value[-a.rows:]) for key, value in data.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(val, f, protocol=4)
    rewards = data["rewards"]
    dones = data["dones"]
    info = {
        "source": Path(a.train_pkl).name,
        "source_sha256": sha256(a.train_pkl),
        "source_rows": n,
        "rows_taken": f"last {a.rows} (rows {n - a.rows}..{n - 1})",
        "in_sample": True,
        "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape)} for k, v in data.items()},
        "out_sha256": sha256(out),
        "summary_full_file": {
            "value_token_min": float(rewards.min()),
            "value_token_max": float(rewards.max()),
            "value_token_mean": float(rewards.mean()),
            "value_token_unique_count": int(np.unique(rewards).size),
            "episode_ends_per_row_mean": float(dones.sum(axis=1).mean()),
            "action_counts": np.bincount(data["actions"].ravel(), minlength=7).tolist(),
        },
    }
    Path(str(out) + ".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
