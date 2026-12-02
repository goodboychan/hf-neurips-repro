"""Parity check: Modal Table 4 runs against the Hugging Face T4 runs of the same sweep.

For every run in the Modal sweep's manifest, download the evaluations.csv of the same
(variant, seed, SG lr) from the public results dataset and compare all rows
(every evaluation step, estimator and scope). Reports, per run and overall, the largest
absolute difference in eval_reward and in mean_squared_l2_error, and whether the files are
identical.

Usage: python compare_hf.py <modal_sweep_dir> <dataset_sweep_path> <out_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

DATASET = "chans/sgprop-mnist-bandit-repro"
KEY = ["step", "estimator", "scope"]
# Other entrants' backprop rows for seeds 0-2 (reward at step 1000; their own hardware).
OTHERS = [
    ("drestaputra/sgprop-mnist-table4-repro (Space)", "0.603 ± 0.012"),
    ("ayodejiades/neurips2026-repro-2605.27946 (dataset; Apple-silicon CPU)", "0.550 ± 0.020"),
]


def main():
    sweep, hf_sweep, out = Path(sys.argv[1]), sys.argv[2].strip("/"), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    manifest = [json.loads(line) for line in (sweep / "manifest.jsonl").read_text().splitlines()
                if line.strip()]
    rows = []
    for m in manifest:
        mine = sweep / m["output_dir"] / "evaluations.csv"
        rec = {"variant": m["variant"], "seed": m["seed"], "sg_lr": m["sg_lr"]}
        if not mine.exists():
            rows.append({**rec, "status": "missing on Modal"})
            continue
        try:
            theirs = Path(hf_hub_download(DATASET, f"{hf_sweep}/{m['output_dir']}/evaluations.csv",
                                          repo_type="dataset"))
        except Exception as exc:  # noqa: BLE001
            rows.append({**rec, "status": f"HF download failed: {exc!r}"[:120]})
            continue
        a, b = pd.read_csv(mine), pd.read_csv(theirs)
        j = a.merge(b, on=KEY, suffixes=("_modal", "_hf"), how="outer", indicator=True)
        method = "backprop" if m["variant"] == "backprop" else "sgprop"
        t4 = j[(j["scope"] == "overall") & (j["estimator"] == method) & (j["step"] > 1)]
        rows.append({
            **rec, "status": "compared",
            "identical_file": mine.read_bytes() == theirs.read_bytes(),
            "rows_unmatched": int((j["_merge"] != "both").sum()),
            "max_abs_diff_reward": float((j["eval_reward_modal"] - j["eval_reward_hf"]).abs().max()),
            "max_abs_diff_mse_all_rows": float(
                (j["mean_squared_l2_error_modal"] - j["mean_squared_l2_error_hf"]).abs().max()),
            "max_abs_diff_mse_table4_x1e3": float(1000 * (
                t4["mean_squared_l2_error_modal"] - t4["mean_squared_l2_error_hf"]).abs().max()),
            "max_rel_diff_mse_table4": float((
                (t4["mean_squared_l2_error_modal"] - t4["mean_squared_l2_error_hf"]).abs()
                / t4["mean_squared_l2_error_hf"].abs()).max()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "parity_hf.csv", index=False)
    ok = df[df["status"] == "compared"]
    lines = ["# Parity: Modal Table 4 sweep vs the Hugging Face T4 sweep", "",
             f"- Modal sweep: `{sweep.name}`; HF runs: `{DATASET}` `{hf_sweep}`",
             f"- Runs compared: {len(ok)} of {len(df)}"]
    if len(ok):
        lines += [
            f"- Identical evaluations.csv files: {int(ok['identical_file'].sum())} of {len(ok)}",
            f"- Largest absolute difference in eval_reward (any step): "
            f"{ok['max_abs_diff_reward'].max():.6g}",
            f"- Largest absolute difference in mean_squared_l2_error (any row): "
            f"{ok['max_abs_diff_mse_all_rows'].max():.6g}",
            f"- Largest absolute difference in the Table 4 MSE (x10^-3, steps 200-1000): "
            f"{ok['max_abs_diff_mse_table4_x1e3'].max():.6g} "
            f"(relative {ok['max_rel_diff_mse_table4'].max():.3g})",
        ]
        per = ok.groupby("variant")[["max_abs_diff_reward", "max_abs_diff_mse_table4_x1e3"]].max()
        lines += ["", "Largest differences by variant:", "",
                  "| variant | reward | Table 4 MSE x10^-3 |", "|---|---|---|"]
        lines += [f"| {v} | {r.max_abs_diff_reward:.4g} | {r.max_abs_diff_mse_table4_x1e3:.4g} |"
                  for v, r in per.iterrows()]
        bp = []
        for seed in (0, 1, 2):
            p = sweep / f"backprop/seed_{seed}/sg_lr_none/evaluations.csv"
            if p.exists():
                e = pd.read_csv(p)
                bp.append(float(e[e["step"] == 1000]["eval_reward"].iloc[0]))
        if len(bp) == 3:
            mean = sum(bp) / 3
            sem = (sum((x - mean) ** 2 for x in bp) / 2 / 3) ** 0.5
            lines += ["", "Backprop, seeds 0-2, reward at step 1000:", "",
                      f"- this Modal sweep: {mean:.3f} ± {sem:.3f} (seeds: "
                      + ", ".join(f"{x:.3f}" for x in bp) + ")"]
            lines += [f"- {name}: {val}" for name, val in OTHERS]
            lines += ["- paper Table 4: 0.521 ± 0.02"]
    lines += ["", "Unmatched or failed runs:", ""]
    bad = df[df["status"] != "compared"]
    lines += [f"- {r.variant} seed {r.seed} lr {r.sg_lr}: {r.status}" for r in bad.itertuples()] or ["- none"]
    (out / "parity_hf.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
