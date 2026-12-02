"""Compare two short training runs bit for bit: per-batch losses, metrics.json and checkpoint tensors.

Usage: python scripts/compare_parity.py RUN_A_DIR RECORD_A RUN_B_DIR RECORD_B [--out OUT.json]
RUN_*_DIR is a train_cv_minigrid --output-dir; RECORD_* is a scripts/record_train.py --record file.
Exits 1 if anything differs.
"""
import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_a"); p.add_argument("record_a"); p.add_argument("run_b"); p.add_argument("record_b")
    p.add_argument("--out")
    a = p.parse_args()
    ra, rb = json.loads(Path(a.record_a).read_text()), json.loads(Path(a.record_b).read_text())
    la = [(r["split"], r["loss"]) for r in ra["batches"]]
    lb = [(r["split"], r["loss"]) for r in rb["batches"]]
    first_diff = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), None)
    losses_equal = len(la) == len(lb) and first_diff is None
    metrics_equal = (Path(a.run_a, "metrics.json").read_text() == Path(a.run_b, "metrics.json").read_text())
    report = {"loaders": [ra["loader"], rb["loader"]], "batches": [len(la), len(lb)],
              "per_batch_losses_bitwise_equal": losses_equal, "first_differing_batch": first_diff,
              "metrics_json_equal": metrics_equal, "max_rss_gib": [ra["max_rss_gib"], rb["max_rss_gib"]],
              "checkpoints": {}}
    ok = losses_equal and metrics_equal
    for ckpt in sorted(Path(a.run_a).glob("epoch_*.pt")):
        sa = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        sb = torch.load(Path(a.run_b, ckpt.name), map_location="cpu", weights_only=False)["model_state_dict"]
        same_keys = list(sa) == list(sb)
        differing = [k for k in sa if not (k in sb and sa[k].dtype == sb[k].dtype and torch.equal(sa[k], sb[k]))]
        report["checkpoints"][ckpt.name] = {"tensors": len(sa), "same_keys": same_keys,
                                            "differing_tensors": differing}
        ok = ok and same_keys and not differing
    report["identical"] = ok
    report["first_losses"] = {"a": la[:5], "b": lb[:5]}
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
