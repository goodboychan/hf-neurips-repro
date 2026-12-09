"""Re-send the first request of an agent trial whose replies came back empty, and record the raw stop reason.

    set -a; . KEYS_FILE; set +a; uv run --no-project --with anthropic python -I rl_env/tools/empty_reply_probe.py \\
        --job RAW_JOB_DIR --model claude-sonnet-5-5 --via sdk >> rl_env/validation/empty_reply_probe.log
    (--via litellm: run it with the Python of the Harbor tool instead, so the call takes Harbor's own path)

terminus-2 records only the reply text and the token counts, not the stop reason, so an empty reply cannot be told
apart from a refusal or a cut-off from the saved trajectory. This sends the trial's first user message (the task
prompt, read from RAW_JOB_DIR/*/agent/trajectory.json) once, with no temperature and no thinking, as terminus-2 did,
and prints the stop reason, the content blocks (type and length, text cut to 200 characters) and the usage. The API
key comes from the environment and is never printed.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def first_prompt(job):
    trial = next(p for p in Path(job).iterdir() if p.is_dir())
    steps = json.loads((trial / "agent" / "trajectory.json").read_text())["steps"]
    return next(s["message"] for s in steps if s.get("source") == "user")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", help="raw job directory whose first user message is re-sent")
    ap.add_argument("--prompt", help="a plain prompt to send instead (a control unrelated to the task)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--via", choices=("sdk", "litellm"), required=True)
    ap.add_argument("--max-tokens", type=int, default=32000)
    args = ap.parse_args()
    assert bool(args.job) != bool(args.prompt), "give --job or --prompt"
    prompt = first_prompt(args.job) if args.job else args.prompt
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    source = f"job {Path(args.job).name}" if args.job else f"control prompt {prompt!r}"
    head = f"{stamp} {args.model} via {args.via}, {source}, prompt {len(prompt)} chars:"
    if args.via == "sdk":
        import anthropic

        client = anthropic.Anthropic()
        with client.messages.stream(model=args.model, max_tokens=args.max_tokens,
                                    messages=[{"role": "user", "content": prompt}]) as stream:
            msg = stream.get_final_message()
        blocks = [(b.type, len(getattr(b, "text", "") or ""), (getattr(b, "text", "") or "")[:200]) for b in msg.content]
        details = getattr(msg, "stop_details", None)
        print(f"{head} anthropic {anthropic.__version__}; stop_reason {msg.stop_reason}; stop_details {details}; "
              f"blocks {blocks}; usage in {msg.usage.input_tokens} out {msg.usage.output_tokens}", flush=True)
    else:
        import litellm

        r = litellm.completion(model=f"anthropic/{args.model}", messages=[{"role": "user", "content": prompt}])
        c = r.choices[0]
        text = c.message.content or ""
        print(f"{head} litellm {litellm.__version__ if hasattr(litellm, '__version__') else '?'}; finish_reason "
              f"{c.finish_reason}; content {len(text)} chars {text[:200]!r}; provider fields "
              f"{getattr(c.message, 'provider_specific_fields', None)}; usage in {r.usage.prompt_tokens} out "
              f"{r.usage.completion_tokens}", flush=True)


if __name__ == "__main__":
    main()
