"""Build the task 1.2 agent-trial tables from the saved jobs in validation/jobs/v12-trial-*/.

    python3 harbor/tools/v12_agent_trials.py [--check | --summary]

Rewrites the block between <!-- tables-v1.2:start --> and <!-- tables-v1.2:end --> in
validation/agent_trials.md (section for task 1.2) and writes validation/agent_trials_v1.2.json (one record
per trial). --check only reports whether the files are up to date (exit 1 if not); --summary prints the
short per-model table for the README and writes nothing. The 1.1 tables (tools/agent_trials.py) are not
touched. Uses only the files Harbor wrote: result.json, verifier/reward.json and details.json (per run: the
hidden seed, exit status, time, error, cells) and agent/trajectory.json (turns).
"""

import importlib.util
import json
import statistics
import sys
from pathlib import Path

HARBOR = Path(__file__).resolve().parents[1]
JOBS = HARBOR / "validation" / "jobs"
DOC = HARBOR / "validation" / "agent_trials.md"
OUT_JSON = HARBOR / "validation" / "agent_trials_v1.2.json"
START, END = "<!-- tables-v1.2:start -->", "<!-- tables-v1.2:end -->"

_spec = importlib.util.spec_from_file_location("agent_trials_v11", HARBOR / "tools" / "agent_trials.py")
v11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v11)
GROUPS, turns, seconds, fmt, sci, mmss, order_key = (v11.GROUPS, v11.turns, v11.seconds, v11.fmt, v11.sci,
                                                     v11.mmss, v11.order_key)


def runs_of(details):
    out = []
    for run in details.get("runs", []):
        failed = [f"{c['algo']} K={c['K']} {c['quantity']}" for c in run.get("cells", [])
                  if c.get("weight", 0) > 0 and not c.get("pass")]
        out.append({"run": run.get("run"), "seed": run.get("seed"), "reward": run.get("reward"),
                    "cells_passed": run.get("cells_passed"), "exit_status": run.get("exit_status"),
                    "seconds": run.get("seconds"), "timed_out": run.get("timed_out"),
                    "error": run.get("error"), "failed_cells": failed})
    return out


def records():
    out = []
    for job in sorted(JOBS.glob("v12-trial-*")):
        for trial in sorted(p for p in job.iterdir() if p.is_dir()):
            res_path = trial / "result.json"
            if not res_path.is_file():
                continue
            r = json.loads(res_path.read_text())
            cfg = r.get("config", {}).get("agent", {})
            ar = r.get("agent_result") or {}
            vr = (r.get("verifier_result") or {}).get("rewards") or {}
            exc = r.get("exception_info") or {}
            details_path = trial / "verifier" / "details.json"
            details = json.loads(details_path.read_text()) if details_path.is_file() else {}
            n_in, n_cache = ar.get("n_input_tokens"), ar.get("n_cache_tokens")
            n_turns, n_bad = turns(trial)
            out.append({
                "job": job.name,
                "trial": trial.name,
                "model": cfg.get("model_name"),
                "agent": cfg.get("name"),
                "agent_kwargs": cfg.get("kwargs"),
                "reward": vr.get("reward"),
                "run_1": vr.get("run_1"),
                "run_2": vr.get("run_2"),
                "valid_file": vr.get("valid_file"),
                **{g: vr.get(g) for g in GROUPS},
                "program": details.get("program"),
                "runs": runs_of(details),
                "agent_sec": seconds(r.get("agent_execution")),
                "verifier_sec": seconds(r.get("verifier")),
                "trial_sec": seconds(r),
                "turns": n_turns,
                "parse_errors": n_bad,
                "input_tokens": n_in,
                "cached_tokens": n_cache,
                "output_tokens": ar.get("n_output_tokens"),
                "cost_usd": ar.get("cost_usd"),
                "exception": exc.get("exception_type"),
                "trajectory": f"jobs/{job.name}/{trial.name}/agent/trajectory.json",
            })
    return out


def run_cell(run):
    if run is None:
        return "–"
    if run.get("error"):
        return f"{run['cells_passed'] or 0}/28 ({run['error'][:60]})"
    t = f", {run['seconds']:.0f} s" if run.get("seconds") is not None else ""
    return f"{run['cells_passed']}/28{t}"


def tables(recs):
    lines = ["### Per trial", "",
             "`run_1` is hidden seed 31056537 (both algorithms converge to the negated construction), `run_2` is "
             "1558646106 (both positive); each cell shows scored numbers passed, and the program's run time in the "
             "verifier or its error.", "",
             "| job | model | reward | run_1 (31056537) | run_2 (1558646106) | sarsa_cos | sarsa_scale | ac_cos | ac_scale "
             "| program | agent time | verifier time | turns | unparsed turns | input tokens | cached | output tokens "
             "| cost (USD) | exception | trajectory |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        runs = {x["run"]: x for x in r["runs"]}
        lines.append(
            f"| `{r['job']}` | `{r['model']}` | **{fmt(r['reward'])}** | {run_cell(runs.get('run_1'))} | "
            f"{run_cell(runs.get('run_2'))} | {fmt(r['sarsa_cos'])} | {fmt(r['sarsa_scale'])} | {fmt(r['ac_cos'])} | "
            f"{fmt(r['ac_scale'])} | {r['program'] or '–'} | {mmss(r['agent_sec'])} | {mmss(r['verifier_sec'])} | "
            f"{fmt(r['turns'])} | {fmt(r['parse_errors'])} | {fmt(r['input_tokens'])} | {fmt(r['cached_tokens'])} | "
            f"{fmt(r['output_tokens'])} | {fmt(r['cost_usd'], 3)} | {r['exception'] or '–'} | [json]({r['trajectory']}) |")
    lines += ["", "### Per model", "",
              "Three trials per model give a rough picture only. Trials that ended in an error (no reward) count as 0 "
              "in the mean.", "",
              "| model | trials | errors | mean reward | min | max | trials at 1.0 | mean agent time | mean turns "
              "| total cost (USD) | mean cost per trial |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    models = {}
    for r in recs:
        models.setdefault(r["model"], []).append(r)
    for m, rs in models.items():
        rew = [r["reward"] if r["reward"] is not None else 0.0 for r in rs]
        cost = [r["cost_usd"] for r in rs if r["cost_usd"] is not None]
        t = [r["agent_sec"] for r in rs if r["agent_sec"] is not None]
        nt = [r["turns"] for r in rs if r["turns"] is not None]
        lines.append(
            f"| `{m}` | {len(rs)} | {sum(1 for r in rs if r['exception'])} | **{statistics.mean(rew):.3f}** | "
            f"{min(rew):.3f} | {max(rew):.3f} | {sum(1 for x in rew if x == 1.0)} | "
            f"{mmss(statistics.mean(t)) if t else '–'} | {statistics.mean(nt) if nt else 0:.1f} | {sum(cost):.3f} | "
            f"{(sum(cost) / len(cost)) if cost else 0:.3f} |")
    by_provider = {}
    for r in recs:
        prov = (r["model"] or "?").split("/")[0]
        by_provider[prov] = by_provider.get(prov, 0.0) + (r["cost_usd"] or 0.0)
    lines += ["", "Cost by provider (Harbor's `cost_usd`, LiteLLM prices): "
              + ", ".join(f"{p} ${c:.3f}" for p, c in sorted(by_provider.items()))
              + f"; total ${sum(by_provider.values()):.3f}."]
    return "\n".join(lines)


def summary(recs):
    lines = ["| model | trials | reward per trial | errors | cost (USD) |", "|---|---|---|---|---|"]
    models = {}
    for r in recs:
        models.setdefault(r["model"], []).append(r)
    for m, rs in models.items():
        rew = ", ".join("error" if r["reward"] is None else f"{r['reward']:.2f}" for r in rs)
        cost = sum(r["cost_usd"] or 0.0 for r in rs)
        lines.append(f"| `{m}` | {len(rs)} | {rew} | {sum(1 for r in rs if r['exception'])} | {cost:.3f} |")
    return "\n".join(lines)


def main():
    recs = sorted(records(), key=order_key)
    if "--summary" in sys.argv:
        print(summary(recs))
        return
    block = f"{START}\n<!-- generated by tools/v12_agent_trials.py; do not edit by hand -->\n\n{tables(recs)}\n\n{END}"
    doc = DOC.read_text()
    if START not in doc:
        raise SystemExit(f"{DOC.name} has no {START} block; add the task 1.2 section first")
    head, _, rest = doc.partition(START)
    _, _, tail = rest.partition(END)
    new_doc = head + block + tail
    new_json = json.dumps(recs, indent=2) + "\n"
    if "--check" in sys.argv:
        ok = DOC.read_text() == new_doc and OUT_JSON.is_file() and OUT_JSON.read_text() == new_json
        print("up to date" if ok else "out of date")
        sys.exit(0 if ok else 1)
    DOC.write_text(new_doc)
    OUT_JSON.write_text(new_json)
    print(f"{len(recs)} trials -> {DOC.relative_to(HARBOR)}, {OUT_JSON.relative_to(HARBOR)}")


if __name__ == "__main__":
    main()
