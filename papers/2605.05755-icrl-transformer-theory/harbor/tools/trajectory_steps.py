"""Print a terminus-2 trajectory as one line per turn: the agent's analysis and the commands it sent.

    python3 harbor/tools/trajectory_steps.py validation/jobs/<job>/<trial>/agent/trajectory.json [--width N]

Turns whose reply terminus-2 could not parse are marked UNPARSED. Used for the failure analysis in
validation/agent_trials.md.
"""

import json
import sys

PARSE_ERROR = "Previous response had parsing errors"


def main():
    path = sys.argv[1]
    width = int(sys.argv[sys.argv.index("--width") + 1]) if "--width" in sys.argv else 160
    data = json.load(open(path))
    for s in data.get("steps") or []:
        if s.get("source") != "agent":
            continue
        msg = s.get("message") if isinstance(s.get("message"), str) else json.dumps(s.get("message"))
        obs = json.dumps(s.get("observation") or {})
        head = (msg or "").strip().splitlines()[0] if (msg or "").strip() else ""
        tag = "UNPARSED " if PARSE_ERROR in obs else ""
        print(f"[{s.get('step_id')}] {tag}{head[:width]}")
        for c in s.get("tool_calls") or []:
            a = c.get("arguments") or {}
            keys = a.get("keystrokes")
            text = keys if isinstance(keys, str) else json.dumps(a)
            print(f"      $ {text.strip()[:width]!r}")
    fm = data.get("final_metrics") or {}
    print("final:", {k: fm.get(k) for k in ("total_prompt_tokens", "total_cached_tokens", "total_completion_tokens", "total_cost_usd")})


if __name__ == "__main__":
    main()
