"""Compare the runs of one Modal sweep with the same runs (variant, seed, SG lr) of earlier sweeps.

Reads local copies of the Volume (`modal volume get sgprop-2605-27946-runs <sweep> <dir>`), or the
same directories from the results dataset (under modal/). For each run of the new sweep and each
earlier sweep that has it: whether evaluations.csv is byte-identical, the largest absolute difference
in eval_reward and the largest relative difference in mean_squared_l2_error over all rows. Standard
library only.

Usage (from the paper folder):
  python scripts/compare_reruns.py OUT.md NEW_SWEEP_DIR EARLIER_SWEEP_DIR [EARLIER_SWEEP_DIR ...]
"""
import csv
import io
import json
import sys
from pathlib import Path


def rows(path):
    return list(csv.DictReader(io.StringIO(path.read_text())))


def compare(a, b):
    ra, rb = rows(a), rows(b)
    if len(ra) != len(rb):
        return None
    dr = dm = 0.0
    for x, y in zip(ra, rb):
        if (x["step"], x["estimator"], x["scope"]) != (y["step"], y["estimator"], y["scope"]):
            return None
        dr = max(dr, abs(float(x["eval_reward"]) - float(y["eval_reward"])))
        my = float(y["mean_squared_l2_error"])
        if my:
            dm = max(dm, abs(float(x["mean_squared_l2_error"]) - my) / abs(my))
    return a.read_bytes() == b.read_bytes(), dr, dm


def main():
    out, new, earlier = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
    manifest = [json.loads(line) for line in (new / "manifest.jsonl").read_text().splitlines()
                if line.strip()]
    lines = [f"# Runs of `{new.name}` against the same runs of earlier sweeps", "",
             "Largest absolute difference in eval_reward and largest relative difference in "
             "mean_squared_l2_error over all rows of evaluations.csv (every step, estimator and scope).", "",
             "| run | earlier sweep | identical file | max abs reward diff | max rel MSE diff |",
             "|---|---|---|---|---|"]
    summary = {e.name: [0, 0, 0.0, 0.0] for e in earlier}
    for m in manifest:
        a = new / m["output_dir"] / "evaluations.csv"
        for e in earlier:
            b = e / m["output_dir"] / "evaluations.csv"
            if not (a.exists() and b.exists()):
                continue
            r = compare(a, b)
            if r is None:
                lines.append(f"| {m['output_dir']} | {e.name} | rows differ in layout | | |")
                continue
            same, dr, dm = r
            s = summary[e.name]
            s[0] += 1; s[1] += same; s[2] = max(s[2], dr); s[3] = max(s[3], dm)
            lines.append(f"| {m['output_dir']} | {e.name} | {same} | {dr:.1e} | {dm:.1e} |")
    lines += ["", "Summary:", ""]
    for name, (n, same, dr, dm) in summary.items():
        lines.append(f"- against `{name}`: {n} runs compared, {same} byte-identical files, largest reward "
                     f"difference {dr:.1e}, largest relative MSE difference {dm:.1e}")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-len(summary):]))


if __name__ == "__main__":
    main()
