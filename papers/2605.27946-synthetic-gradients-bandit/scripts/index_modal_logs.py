"""Index the per-run logs of the Modal sweeps (downloaded with `modal volume get`).

Writes logs/modal/RUN_LOGS.md: one line per run directory with its status, wall time, hardware,
and the size and SHA-256 of its run.log (and of any run.log.attempt<k>), with links to the copy
in the results dataset. The logs themselves (about 0.1-0.3 MB each) stay on the Hub.

Usage (from the paper folder): python scripts/index_modal_logs.py <local copy of the volume> <dataset path prefix>
"""
import hashlib
import json
import sys
from pathlib import Path

DATASET = "https://huggingface.co/datasets/chans/sgprop-mnist-bandit-repro/blob/main"


def main():
    root, prefix = Path(sys.argv[1]), sys.argv[2].strip("/")
    out = ["# Per-run logs of the Modal sweeps", "",
           f"Copies of the Modal Volume `sgprop-2605-27946-runs` are in the results dataset under "
           f"[`{prefix}/`]({DATASET}/{prefix}). Each run directory holds `config.json`, "
           "`evaluations.csv`, `run.log` (train.py output) and `run_meta.json` (command, wall time, "
           "hardware, exit status); earlier attempts, if any, as `run.log.attempt<k>`.", ""]
    for sweep in sorted(p for p in root.iterdir() if (p / "manifest.jsonl").exists()):
        manifest = [json.loads(line) for line in (sweep / "manifest.jsonl").read_text().splitlines()
                    if line.strip()]
        statuses = {}
        rows = []
        for m in manifest:
            d = sweep / m["output_dir"]
            meta = json.loads((d / "run_meta.json").read_text()) if (d / "run_meta.json").exists() else {}
            status = meta.get("status", "no run_meta.json")
            statuses[status] = statuses.get(status, 0) + 1
            info = meta.get("info", {})
            hw = info.get("gpu") or info.get("cpu_model", "")
            for log in sorted(d.glob("run.log*")):
                data = log.read_bytes()
                rel = f"{prefix}/{sweep.name}/{m['output_dir']}/{log.name}"
                rows.append(f"| [{m['output_dir']}/{log.name}]({DATASET}/{rel}) | {status} | "
                            f"{meta.get('wall_s', '')} | {hw} | {len(data):,} | "
                            f"`{hashlib.sha256(data).hexdigest()}` |")
        out += [f"## {sweep.name}", "",
                f"{len(manifest)} runs: " + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items())),
                "", "| log | status | wall s | hardware | bytes | sha256 |", "|---|---|---|---|---|---|",
                *rows, ""]
    Path("logs/modal").mkdir(parents=True, exist_ok=True)
    Path("logs/modal/RUN_LOGS.md").write_text("\n".join(out))
    print(f"indexed {sum(1 for line in out if line.startswith('| ['))} logs")


if __name__ == "__main__":
    main()
