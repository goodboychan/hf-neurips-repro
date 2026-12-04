"""Check that Harbor's LiteLLM wrapper (the one terminus-2 uses) can call and price each model.

    bash -c 'set -a; . <key file>; set +a; exec <harbor venv python> -I harbor/tools/route_check.py MODEL ...'

One short two-turn call per model through harbor.llms.lite_llm.LiteLLM with terminus-2's defaults
(no temperature, no reasoning effort, Chat Completions). Prints, per model, whether the call worked,
Harbor's context and output limits, the tokens and Harbor's cost_usd (0 means LiteLLM had no
price). Never prints a key.
"""

import asyncio
import json
import sys

from harbor.llms.lite_llm import LiteLLM


async def check(model):
    llm = LiteLLM(model_name=model)
    row = {"model": model, "context_limit": llm.get_model_context_limit()}
    try:
        row["output_limit"] = llm.get_model_output_limit()
    except Exception as exc:  # noqa: BLE001
        row["output_limit"] = f"{type(exc).__name__}"
    history = [{"role": "user", "content": "Remember the number 7."},
               {"role": "assistant", "content": "I will remember 7."}]
    try:
        resp = await llm.call(prompt="Reply with the number only.", message_history=history)
        u = resp.usage
        row.update(ok=True, reply=(resp.content or "").strip()[:20], prompt_tokens=u.prompt_tokens,
                   cached_tokens=u.cache_tokens, completion_tokens=u.completion_tokens, cost_usd=u.cost_usd)
    except Exception as exc:  # noqa: BLE001
        row.update(ok=False, error=f"{type(exc).__name__}: {str(exc)[:200]}")
    return row


async def main():
    for model in sys.argv[1:]:
        print(json.dumps(await check(model)))


if __name__ == "__main__":
    asyncio.run(main())
