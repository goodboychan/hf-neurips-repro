"""Build the agent-trial tables from the saved jobs in validation/jobs/trial-*/.

    python3 harbor/tools/agent_trials.py [--check | --summary]

Rewrites the block between <!-- tables:start --> and <!-- tables:end --> in
validation/agent_trials.md and writes validation/agent_trials.json (one record per trial).
With --check it only reports whether the files are up to date (exit 1 if not); with --summary it prints
the short per-model table used in the README (*Agent trials → Results*) and writes nothing.
Uses only the standard library and the files Harbor wrote: result.json (rewards, timings, tokens,
cost, exception), verifier/details.json (per-cell errors; the submitted numbers are also compared with
those of the v1.1 oracle on the same machine, jobs/v11-oracle-arm64) and agent/trajectory.json (turns).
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
# Table order: by tier as in the README plan (frontier, Opus, mid, small), Anthropic first in a tier.
MODEL_ORDER = ["anthropic/claude-fable-5-2", "openai/gpt-6.2-astra", "anthropic/claude-opus-5-5",
               "anthropic/claude-sonnet-5-5", "openai/gpt-6.2-sol", "anthropic/claude-haiku-5-5", "openai/gpt-6-luna"]


def order_key(rec):
    m = rec["model"]
    return (MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER), m or "", rec["job"])


def seconds(timing):
    if not timing or not timing.get("started_at") or not timing.get("finished_at"):
        return None
    f = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00"))  # noqa: E731
    return (f(timing["finished_at"]) - f(timing["started_at"])).total_seconds()


PARSE_ERROR = "Previous response had parsing errors"


def turns(trial_dir):
    """(agent turns, turns whose reply terminus-2 could not parse), or (None, None)."""
    traj = trial_dir / "agent" / "trajectory.json"
    if not traj.is_file():
        return None, None
    steps = [s for s in json.loads(traj.read_text()).get("steps") or [] if s.get("source") == "agent"]
    bad = sum(1 for s in steps if PARSE_ERROR in json.dumps(s.get("observation") or {}))
    return len(steps), bad


ORACLE = JOBS / "v11-oracle-arm64"  # the oracle on the same machine and task version as the trials


def submitted(trial_dir):
    path = trial_dir / "verifier" / "details.json"
    if not path.is_file():
        return {}
    return {(c["algo"], c["K"], c["quantity"]): c.get("submitted")
            for c in json.loads(path.read_text()).get("cells", [])}


def oracle_values():
    trials = [p for p in ORACLE.iterdir() if p.is_dir()] if ORACLE.is_dir() else []
    return submitted(trials[0]) if len(trials) == 1 else {}


def vs_oracle(values, oracle):
    """Largest |agent - oracle| over the 32 numbers; None if a number is missing or not numeric."""
    if not oracle or set(values) != set(oracle):
        return None
    if not all(isinstance(values[k], (int, float)) and not isinstance(values[k], bool) for k in oracle):
        return None
    return max(abs(values[k] - oracle[k]) for k in oracle)


def records():
    oracle = oracle_values()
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
            cells = details.get("cells", [])
            failed = [f"{c['algo']} K={c['K']} {c['quantity']}" for c in cells
                      if c.get("weight", 0) > 0 and not c.get("pass")]

            def max_err(prefix):
                errs = [c["abs_error"] for c in cells if c["quantity"].startswith(prefix)
                        and c.get("weight", 0) > 0 and c.get("abs_error") is not None]
                return max(errs) if errs else None
            n_in, n_cache = ar.get("n_input_tokens"), ar.get("n_cache_tokens")
            n_turns, n_bad = turns(trial)
            api_ms = (ar.get("metadata") or {}).get("api_request_times_msec") or []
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
                "max_err_cos": max_err("cos"),
                "max_err_scale": max_err("scale"),
                "max_diff_vs_local_oracle": vs_oracle(submitted(trial), oracle),
                "agent_sec": seconds(r.get("agent_execution")),
                "api_wait_sec": sum(api_ms) / 1000 if api_ms else None,
                "slowest_api_call_sec": max(api_ms) / 1000 if api_ms else None,
                "trial_sec": seconds(r),
                "turns": n_turns,
                "parse_errors": n_bad,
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


def sci(x):
    return "–" if x is None else ("0" if x == 0 else f"{x:.1e}")


def mmss(s):
    return "–" if s is None else f"{int(s // 60)}:{int(s % 60):02d}"


def tables(recs):
    lines = ["### Per trial", "",
             "| job | model | reward | sarsa_cos | sarsa_scale | ac_cos | ac_scale | valid file | max error cos / scale | max diff vs local oracle | agent time | of which API wait | turns "
             "| unparsed turns | input tokens | cached | output tokens | cost (USD) | exception | trajectory |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        lines.append(
            f"| `{r['job']}` | `{r['model']}` | **{fmt(r['reward'])}** | {fmt(r['sarsa_cos'])} | "
            f"{fmt(r['sarsa_scale'])} | {fmt(r['ac_cos'])} | {fmt(r['ac_scale'])} | {fmt(r['valid_file'], 0)} | "
            f"{sci(r['max_err_cos'])} / {sci(r['max_err_scale'])} | {sci(r['max_diff_vs_local_oracle'])} | {mmss(r['agent_sec'])} | {mmss(r['api_wait_sec'])} | {fmt(r['turns'])} | {fmt(r['parse_errors'])} | {fmt(r['input_tokens'])} | {fmt(r['cached_tokens'])} | "
            f"{fmt(r['output_tokens'])} | {fmt(r['cost_usd'], 3)} | {r['exception'] or '–'} | "
            f"[json]({r['trajectory']}) |")
    lines += ["", "### Per model", "",
              "Three trials per model give a rough picture only.", "",
              "Trials that ended in an error (no reward) count as 0 in the mean.", "",
              "| model | trials | errors | mean reward | min | max | mean agent time | median agent time | mean turns "
              "| unparsed turns (all trials) | total cost (USD) | mean cost per trial |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    models = {}
    for r in recs:
        models.setdefault(r["model"], []).append(r)
    for m, rs in models.items():
        rew = [r["reward"] if r["reward"] is not None else 0.0 for r in rs]
        cost = [r["cost_usd"] for r in rs if r["cost_usd"] is not None]
        t = [r["agent_sec"] for r in rs if r["agent_sec"] is not None]
        nt = [r["turns"] for r in rs if r["turns"] is not None]
        bad = sum(r["parse_errors"] or 0 for r in rs)
        lines.append(
            f"| `{m}` | {len(rs)} | {sum(1 for r in rs if r['exception'])} | **{statistics.mean(rew):.3f}** | {min(rew):.3f} | {max(rew):.3f} | "
            f"{mmss(statistics.mean(t)) if t else '–'} | {mmss(statistics.median(t)) if t else '–'} | "
            f"{statistics.mean(nt) if nt else 0:.1f} | {bad} of {sum(nt)} | {sum(cost):.3f} | "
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
    lines = ["| model | trials | reward per trial | errors | median agent time (trials without error) | cost (USD) |",
             "|---|---|---|---|---|---|"]
    models = {}
    for r in recs:
        models.setdefault(r["model"], []).append(r)
    for m, rs in models.items():
        rew = ", ".join("error" if r["reward"] is None else f"{r['reward']:.2f}" for r in rs)
        t = [r["agent_sec"] for r in rs if r["agent_sec"] is not None and not r["exception"]]
        cost = sum(r["cost_usd"] or 0.0 for r in rs)
        lines.append(f"| `{m}` | {len(rs)} | {rew} | {sum(1 for r in rs if r['exception'])} | "
                     f"{mmss(statistics.median(t)) if t else '–'} | {cost:.3f} |")
    return "\n".join(lines)


def main():
    recs = sorted(records(), key=order_key)
    if "--summary" in sys.argv:
        print(summary(recs))
        return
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
