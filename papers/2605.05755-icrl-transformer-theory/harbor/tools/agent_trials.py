"""Build the agent-trial tables from the saved jobs in validation/jobs/trial-*/.

    python3 harbor/tools/agent_trials.py [--check]

Rewrites the block between <!-- tables:start --> and <!-- tables:end --> in
validation/agent_trials.md and writes validation/agent_trials.json (one record per trial).
With --check it only reports whether the files are up to date (exit 1 if not).
Uses only the standard library and the files Harbor wrote: result.json (rewards, timings, tokens,
cost, exception), verifier/details.json (per-cell errors) and agent/trajectory.json (turns).
"""

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

HARBOR = Path(__file__).resolve().parents[1]
JOBS = HARBOR / "validation" / "jobs"
DOC = HARBOR / "validation" / "agent_trials.md"
OUT_JSON = HARBOR / "validation" / "agent_trials.json"
START, END = "<!-- tables:start -->", "<!-- tables:end -->"
GROUPS = ("sarsa_cos", "sarsa_scale", "ac_cos", "ac_scale")


def seconds(timing):
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    f = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))  # noqa: E731
    return (f(timing["finished_at"]) - f(timing["started_at"])).total_seconds()


def turns(trial_dir):
    traj = trial_dir / "agent" / "trajectory.json"
    if not traj.is_file():
        return None
    data = json.loads(traj.read_text())
    steps = data.get("steps") or []
    return sum(1 for s in steps if s.get("source") == "agent")


def records():
    out = []
    for job in sorted(JOBS.glob("trial-*")):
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
            failed = [f"{c['algo']} K={c['K']} {c['quantity']}" for c in details.get("cells", [])
                      if c.get("weight", 0) > 0 and not c.get("pass")]
            n_in, n_cache = ar.get("n_input_tokens"), ar.get("n_cache_tokens")
            out.append({
                "job": job.name,
                "trial": trial.name,
                "model": cfg.get("model_name"),
                "agent": cfg.get("name"),
                "agent_kwargs": cfg.get("kwargs"),
                "reward": vr.get("reward"),
                "valid_file": vr.get("valid_file"),
                **{g: vr.get(g) for g in GROUPS},
                "cells_passed": details.get("cells_passed"),
                "failed_cells": failed,
                "agent_sec": seconds(r.get("agent_execution")),
                "trial_sec": seconds(r),
                "turns": turns(trial),
                "input_tokens": n_in,
                "cached_tokens": n_cache,
                "uncached_input_tokens": (n_in - n_cache) if n_in is not None and n_cache is not None else None,
                "output_tokens": ar.get("n_output_tokens"),
                "cost_usd": ar.get("cost_usd"),
                "exception": exc.get("exception_type"),
                "trajectory": f"jobs/{job.name}/{trial.name}/agent/trajectory.json",
            })
    return out


def fmt(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return f"{x:,}" if isinstance(x, int) else str(x)


def mmss(s):
    return "–" if s is None else f"{int(s // 60)}:{int(s % 60):02d}"


def tables(recs):
    lines = ["### Per trial", "",
             "| job | model | reward | sarsa_cos | sarsa_scale | ac_cos | ac_scale | valid file | agent time | turns "
             "| input tokens | cached | output tokens | cost (USD) | exception | trajectory |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        lines.append(
            f"| `{r['job']}` | `{r['model']}` | **{fmt(r['reward'])}** | {fmt(r['sarsa_cos'])} | "
            f"{fmt(r['sarsa_scale'])} | {fmt(r['ac_cos'])} | {fmt(r['ac_scale'])} | {fmt(r['valid_file'], 0)} | "
            f"{mmss(r['agent_sec'])} | {fmt(r['turns'])} | {fmt(r['input_tokens'])} | {fmt(r['cached_tokens'])} | "
            f"{fmt(r['output_tokens'])} | {fmt(r['cost_usd'], 2)} | {r['exception'] or '–'} | "
            f"[json]({r['trajectory']}) |")
    lines += ["", "### Per model", "",
              "Three trials per model give a rough picture only.", "",
              "| model | trials | mean reward | min | max | mean agent time | total cost (USD) | mean cost per trial |",
              "|---|---|---|---|---|---|---|---|"]
    models = {}
    for r in recs:
        models.setdefault(r["model"], []).append(r)
    for m, rs in models.items():
        rew = [r["reward"] if r["reward"] is not None else 0.0 for r in rs]
        cost = [r["cost_usd"] for r in rs if r["cost_usd"] is not None]
        t = [r["agent_sec"] for r in rs if r["agent_sec"] is not None]
        lines.append(
            f"| `{m}` | {len(rs)} | **{statistics.mean(rew):.3f}** | {min(rew):.3f} | {max(rew):.3f} | "
            f"{mmss(statistics.mean(t)) if t else '–'} | {sum(cost):.2f} | "
            f"{(sum(cost) / len(cost)) if cost else 0:.2f} |")
    by_provider = {}
    for r in recs:
        prov = (r["model"] or "?").split("/")[0]
        by_provider[prov] = by_provider.get(prov, 0.0) + (r["cost_usd"] or 0.0)
    lines += ["", "Cost by provider (Harbor's `cost_usd`, LiteLLM prices): "
              + ", ".join(f"{p} ${c:.2f}" for p, c in sorted(by_provider.items()))
              + f"; total ${sum(by_provider.values()):.2f}."]
    return "\n".join(lines)


def main():
    recs = records()
    block = f"{START}\n<!-- generated by tools/agent_trials.py; do not edit by hand -->\n\n{tables(recs)}\n\n{END}"
    doc = DOC.read_text() if DOC.is_file() else f"# Agent trials\n\n{START}\n{END}\n"
    head, _, rest = doc.partition(START)
    _, _, tail = rest.partition(END)
    new_doc = head + block + tail
    new_json = json.dumps(recs, indent=2) + "\n"
    if "--check" in sys.argv:
        ok = DOC.is_file() and DOC.read_text() == new_doc and OUT_JSON.is_file() and OUT_JSON.read_text() == new_json
        print("up to date" if ok else "out of date")
        sys.exit(0 if ok else 1)
    DOC.write_text(new_doc)
    OUT_JSON.write_text(new_json)
    print(f"{len(recs)} trials -> {DOC.relative_to(HARBOR)}, {OUT_JSON.relative_to(HARBOR)}")


if __name__ == "__main__":
    main()
