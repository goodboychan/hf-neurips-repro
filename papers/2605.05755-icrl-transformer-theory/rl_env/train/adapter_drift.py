"""How much the LoRA adapter moves between saved checkpoints (a diagnostic added after seeing the run; not
pre-registered). Uses only the saved weights: no data, no model.

    python3 rl_env/train/adapter_drift.py RUN_DIR --out rl_env/results/adapter_drift.json

For each checkpoint t (checkpoint-25, -50, ...) and each adapted module, the weight change the adapter adds to the
base model is dW_t = (alpha / r) * B_t @ A_t. Reported per checkpoint, summed over all modules (Frobenius norms):
  - size:        ||dW_t||
  - step change: ||dW_t - dW_prev|| / ||dW_t||, prev = the checkpoint before (25 steps earlier)
  - raw change:  ||theta_t - theta_prev|| / ||theta_t|| over the LoRA matrices A and B themselves
The norms are computed from r x r products (||B A||^2 = tr(B^T B A A^T)), so no full-size matrix is formed.
On steps where every group has the same reward, the gradient is exactly 0 (beta = 0), but AdamW still steps with its
decaying first moment (weight decay is 0 in this run), so the adapter keeps moving a little; this measures how much.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from safetensors import safe_open


def load(ckpt):
    with safe_open(str(ckpt / "adapter_model.safetensors"), "np") as f:
        tensors = {k: f.get_tensor(k).astype(np.float64) for k in f.keys()}
    cfg = json.loads((ckpt / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    mods = {}
    for k, v in tensors.items():
        m = re.fullmatch(r"(.*)\.lora_([AB])\.weight", k)
        mods.setdefault(m.group(1), {})[m.group(2)] = v
    return mods, scale


def inner(m1, m2, s1, s2):
    """<dW1, dW2>_F for dW = s * B @ A, via r x r products."""
    return s1 * s2 * float(np.trace((m1["B"].T @ m2["B"]) @ (m2["A"] @ m1["A"].T)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ckpts = sorted((p for p in args.run.glob("checkpoint-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[1]))
    rows, prev = [], None
    for c in ckpts:
        mods, s = load(c)
        sq = sum(inner(m, m, s, s) for m in mods.values())
        row = dict(step=int(c.name.split("-")[1]), modules=len(mods), dW_norm=sq ** 0.5)
        raw = sum(float((m[x] ** 2).sum()) for m in mods.values() for x in "AB")
        if prev is not None:
            pmods, ps = prev
            cross = sum(inner(mods[k], pmods[k], s, ps) for k in mods)
            psq = sum(inner(m, m, ps, ps) for m in pmods.values())
            row["dW_change_rel"] = max(sq + psq - 2 * cross, 0.0) ** 0.5 / sq ** 0.5
            row["raw_change_rel"] = (sum(float(((mods[k][x] - pmods[k][x]) ** 2).sum())
                                         for k in mods for x in "AB") / raw) ** 0.5
        rows.append(row)
        prev = (mods, s)
        print(f"step {row['step']:>3}: ||dW|| {row['dW_norm']:.4f}" + (
            f"; change since previous checkpoint {row['dW_change_rel']:.4f} of ||dW|| "
            f"(LoRA matrices: {row['raw_change_rel']:.4f})" if "dW_change_rel" in row else ""), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": args.run.name, "checkpoints": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
