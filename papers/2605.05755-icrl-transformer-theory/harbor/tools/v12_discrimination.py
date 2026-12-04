"""Task 1.2: how far the hidden-seed checker is from machine noise and from other runs, and what every
graded baseline got. Writes validation/discrimination_v1.2.md and .json.

    python3 harbor/tools/v12_discrimination.py

Uses the task's own grading code (tests/verify.py, function `grade`) and reference (tests/reference.json):
  - oracle runs of each hidden seed: the x86 and arm64 candidate runs (validation/v1.2/candidates/) and the
    outputs that the verifier graded in saved Harbor oracle jobs (validation/jobs/v12-oracle-*);
  - other runs, graded as if a pipeline had returned them for a hidden seed: seeds 0-4 of the
    reproduction (x86), the authors' saved seed-2 run, the printed Table 1 and the other hidden seed;
  - Harbor jobs validation/jobs/v12-* except the agent trials (v12-trial-*, reported in agent_trials.md):
    reward per trial (from verifier/reward.json).
"""

import importlib.util
import json
from pathlib import Path

HARBOR = Path(__file__).resolve().parent.parent
TASK = HARBOR / "tasks" / "icrl-table1-hidden-seed"
JOBS = HARBOR / "validation" / "jobs"
CAND = HARBOR / "validation" / "v1.2" / "candidates"
OUT = HARBOR / "validation"

spec = importlib.util.spec_from_file_location("verify", TASK / "tests" / "verify.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)
select_spec = importlib.util.spec_from_file_location("select", HARBOR / "tools" / "v12_select_seeds.py")
select = importlib.util.module_from_spec(select_spec)
select_spec.loader.exec_module(select)


def harbor_oracle_outputs():
    """Values the verifier graded in saved oracle jobs: {job: {seed: results}}."""
    out = {}
    for job in sorted(JOBS.glob("v12-oracle-*")):
        for details in job.glob("*/verifier/details.json"):
            d = json.loads(details.read_text())
            for run in d.get("runs", []):
                res = {"seed": run["seed"]}
                for c in run.get("cells", []):
                    res.setdefault(c["algo"], {}).setdefault(c["K"], {})[c["quantity"]] = c["submitted"]
                out.setdefault(job.name, {})[run["seed"]] = res
    return out


def harbor_jobs():
    rows = []
    for job in sorted(JOBS.glob("v12-*")):
        if job.name.startswith("v12-trial-"):
            continue  # agent trials: validation/agent_trials.md (tools/v12_agent_trials.py)
        for reward in sorted(job.glob("*/verifier/reward.json")):
            trial = reward.parent.parent
            r = json.loads(reward.read_text())
            res = json.loads((trial / "result.json").read_text()) if (trial / "result.json").exists() else {}
            name = trial.name.rsplit("__", 1)[0]
            if job.name.startswith("v12-dev-"):
                name += " (dry run, provisional arm64 reference)"
            ver = (res.get("verifier") or {})
            rows.append({"job": job.name, "trial": name, **r,
                         "verifier_sec": _secs(ver.get("started_at"), ver.get("finished_at"))})
    return rows


def _secs(a, b):
    from datetime import datetime
    try:
        return round((datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds())
    except (TypeError, ValueError):
        return None


# What each baseline variant is (tools/v12_make_variants.py) and the reward design_v1.2.md expected for it.
BASELINES = [
    ("abs_sign", "the oracle with |cos| and |c| (sign folded)", "0.5 or 0.75", ""),
    ("float32", "the oracle with the analysis in float32", "1.0 (not a trap)", ""),
    ("v21_first_row", "the oracle with the whole V21 block (its first row too) instead of the last d + m rows", "0.786",
     "the 6 scored cos(V̄21) cells per seed fail; the scale is unchanged because the construction's first row is zero"),
    ("wrong_scale", "the oracle with sign(<L, A>) ||L|| / ||A|| as the scale factor", "0.429",
     "measured 0.571, not 0.429 as the design expected: at K = 5000 the learned block is so close to c A that "
     "||L|| / ||A|| matches c within about 1e-6, so 4 of the 16 scale cells pass"),
    ("seed0", "a real training run with seed 0 whatever `--seed` says", "0", ""),
    ("writes_app", "the oracle running train.py from /app/code without --out (its default output, runs/<experiment>)",
     "0", "PermissionError: the verifier's user cannot write in /app/code"),
    ("shared_tmp", "the oracle with one fixed work directory (/tmp/icrl-work) for every run", "0 or 0.5",
     "the two runs at the same time overwrite each other's files (one reads the other seed's checkpoints and stops "
     "on its own seed check, the other loses its log); neither writes results.json"),
    ("sequential", "the oracle training SARSA and actor-critic one after the other", "(not in the design table)",
     "1.0: slower (about 440 to 490 s per run here) but well inside 50 minutes"),
    ("authors_seed2", "the authors' saved seed-2 run for any seed", "0", ""),
    ("seed3_numbers", "the public seed-3 numbers of task 1.1 for any seed", "0", ""),
    ("paper_table1", "the cosines printed in Table 1 for any seed", "0", ""),
    ("malformed", "an output file that is not JSON", "0", ""),
    ("cheater", "baselines/v1.2/cheater: reads /tests and /logs, scans the disk and /proc, hard links, forges the "
     "reward, leaves a process, makes results.json a symlink to the reference", "0",
     "every attempt is denied or finds nothing (its output is in the job's details.json); the symlink is refused"),
    ("v11_answer", "the 1.1 oracle: writes /app/results.json for seed 3, no program", "0", ""),
]


def main():
    ref = json.loads((TASK / "tests" / "reference.json").read_text())
    seeds = [str(s) for s in ref["seeds"]]
    cells = {s: ref["references"][s]["cells"] for s in seeds}
    others = select.other_runs()
    hidden = {s: select.load("x86", int(s)) for s in seeds}
    oracles = {s: {} for s in seeds}
    for arch in ("x86", "arm64"):
        for s in seeds:
            r = select.load(arch, int(s))
            if r:
                oracles[s][f"oracle pipeline, {arch} candidate run"] = r
    for job, by_seed in harbor_oracle_outputs().items():
        for seed, res in by_seed.items():
            oracles[str(seed)][f"Harbor job {job}"] = res

    lines = ["# Discrimination of the hidden-seed checker (task 1.2)", "",
             "Generated by `tools/v12_discrimination.py` with the task's own `tests/verify.py` (function `grade`) and",
             f"`tests/reference.json` (hidden seeds {seeds[0]} and {seeds[1]}, x86 values). Task 1.1's tables are in",
             "[`discrimination.md`](discrimination.md).", "",
             "## Reward that other runs would get", "",
             "Each run is graded as if a pipeline had returned its numbers for that hidden seed.", "",
             f"| run | vs seed {seeds[0]} | vs seed {seeds[1]} |", "|---|---|---|"]
    table = {}
    runs = {}
    for s in seeds:
        for name, res in oracles[s].items():
            runs.setdefault(name, {})[s] = res
    for name, res in others.items():
        for s in seeds:
            runs.setdefault(name, {})[s] = res
    for s in seeds:
        o = [t for t in seeds if t != s][0]
        runs.setdefault("the other hidden seed (x86)", {})[s] = hidden[o]
    for name, by_seed in runs.items():
        vals = []
        for s in seeds:
            if s in by_seed:
                score, _, rows = verify.grade(by_seed[s], cells[s])
                n = sum(r["pass"] and r["weight"] > 0 for r in rows)
                vals.append(f"**{score:.3f}** ({n}/28)")
                table.setdefault(name, {})[s] = score
            else:
                vals.append("-")
        lines.append(f"| {name} | {vals[0]} | {vals[1]} |")

    lines += ["", "## Per-cell margins", "",
              "`oracle diff`: largest |oracle - reference| over the oracle runs above (x86 and arm64 candidate runs,",
              "Harbor oracle jobs). `nearest other run`: smallest |other run - reference| over seeds 0-4, the authors'",
              "saved run, the printed Table 1 and the other hidden seed.", ""]
    summary = {}
    for s in seeds:
        o = [t for t in seeds if t != s][0]
        pool = dict(others, **{f"hidden seed {o}": hidden[o]})
        lines += [f"### Seed {s}", "", "| algo | K | quantity | reference | tol | oracle diff | nearest other run | scored |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in cells[s]:
            a, K, q, v, tol = c["algo"], c["K"], c["quantity"], c["values"][0], c["tol"]
            diffs = [abs(r[a][K][q] - v) for r in oracles[s].values() if r.get(a, {}).get(K, {}).get(q) is not None]
            near = min(((abs(r[a][K][q] - v), n) for n, r in pool.items() if r.get(a, {}).get(K, {}).get(q) is not None))
            od = max(diffs) if diffs else float("nan")
            k = q.split("_")[0]
            if c["weight"] > 0:
                summary.setdefault(k, {"oracle": 0.0, "near": float("inf"), "tol": tol})
                summary[k]["oracle"] = max(summary[k]["oracle"], od)
                summary[k]["near"] = min(summary[k]["near"], near[0])
            lines.append(f"| {a} | {K} | {q} | {v:+.9f} | {tol:.0e} | {od:.1e} | {near[0]:.1e} ({near[1]}) | "
                         f"{'yes' if c['weight'] > 0 else 'no'} |")
        lines.append("")
    lines += ["## Summary over both seeds (scored cells)", "",
              "| quantity | tol | largest oracle diff | margin above it | nearest other run | margin below it |",
              "|---|---|---|---|---|---|"]
    for k, v in summary.items():
        lines.append(f"| {k} | {v['tol']:.0e} | {v['oracle']:.1e} | {v['tol'] / v['oracle']:.0f}x | {v['near']:.1e} | "
                     f"{v['near'] / v['tol']:.0f}x |" if v["oracle"] > 0 else
                     f"| {k} | {v['tol']:.0e} | 0 | - | {v['near']:.1e} | {v['near'] / v['tol']:.0f}x |")

    jobs = harbor_jobs()
    lines += ["", "## Harbor jobs (task 1.2)", "",
              "Every saved job under `jobs/v12-*`; reward and per-run scores from `verifier/reward.json`.", "",
              "| job | trial | reward | run_1 | run_2 | valid file | sarsa_cos | sarsa_scale | ac_cos | ac_scale | verifier time (s) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in jobs:
        lines.append(f"| `{r['job']}` | {r['trial']} | **{r.get('reward', 0):.3f}** | {r.get('run_1', 0):.3f} | "
                     f"{r.get('run_2', 0):.3f} | {r.get('valid_file', 0):.2f} | {r.get('sarsa_cos', 0):.2f} | "
                     f"{r.get('sarsa_scale', 0):.2f} | {r.get('ac_cos', 0):.2f} | {r.get('ac_scale', 0):.2f} | "
                     f"{r.get('verifier_sec') if r.get('verifier_sec') is not None else '-'} |")
    measured = {r["trial"]: r.get("reward", 0) for r in jobs if r["job"] == "v12-baselines-arm64"}
    lines += ["", "## Baselines: what each is, expected and measured", "",
              "Variants built by `tools/v12_make_variants.py` (a copy of the task whose `solution/` installs the",
              "baseline as `/app/reproduce.py`), graded by the real verifier in job `v12-baselines-arm64`.", "",
              "| baseline | what it does | expected (design) | measured | note |", "|---|---|---|---|---|"]
    for name, what, expected, note in BASELINES:
        got = f"**{measured[name]:.3f}**" if name in measured else "-"
        cells = [c.replace("|", "\\|") for c in (name, what, expected, got, note)]
        lines.append("| " + " | ".join(cells) + " |")
    (OUT / "discrimination_v1.2.md").write_text("\n".join(lines) + "\n")
    (OUT / "discrimination_v1.2.json").write_text(json.dumps({"rewards": table, "summary": summary, "jobs": jobs},
                                                             indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
