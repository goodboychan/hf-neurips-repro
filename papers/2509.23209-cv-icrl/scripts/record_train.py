"""Run the authors' train_cv_minigrid.main and record every batch loss and its wall time.

Used for the loader-parity check (author MinigridDataset vs scripts/train_uint8.py) and for the
timing run. train_cv_minigrid.loss_for_batch is wrapped, not changed: the wrapper calls it and
stores loss.item() (the exact float32 value), the split and a timestamp. With --loader uint8 the
dataset class is replaced as in scripts/train_uint8.py.

Usage (from external/CV-ICRL, with it on PYTHONPATH):
    python ../../scripts/record_train.py --loader {author,uint8} --record OUT.json -- <trainer args>
"""
import argparse
import json
import os
import resource
import sys
import time

import torch

import train_cv_minigrid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_uint8 import Uint8MinigridDataset  # noqa: E402


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: record_train.py --loader {author,uint8} --record OUT.json -- <trainer args>")
    split_at = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--loader", choices=["author", "uint8"], required=True)
    p.add_argument("--record", required=True)
    a = p.parse_args(argv[:split_at])
    trainer_args = argv[split_at + 1:]

    if a.loader == "uint8":
        train_cv_minigrid.MinigridDataset = Uint8MinigridDataset
    records = []
    original = train_cv_minigrid.loss_for_batch

    def recording_loss(model, batch, method):
        loss = original(model, batch, method)
        records.append({"split": "train" if model.training else "val",
                        "loss": loss.item(), "t": time.time()})
        return loss

    train_cv_minigrid.loss_for_batch = recording_loss
    t0 = time.time()
    train_cv_minigrid.main(trainer_args)
    t1 = time.time()
    out = {
        "loader": a.loader,
        "trainer_args": trainer_args,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "start": t0,
        "end": t1,
        "max_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "batches": records,
    }
    with open(a.record, "w") as f:
        json.dump(out, f, indent=1)
    train = [r for r in records if r["split"] == "train"]
    print(f"[record_train] {len(train)} train batches; first batch after {train[0]['t'] - t0:.1f} s "
          f"(data loading); max RSS {out['max_rss_gib']:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
