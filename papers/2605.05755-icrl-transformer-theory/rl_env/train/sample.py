"""Sample programs from a model on a set of variants and score them in the GRPO sandbox (calibration, evaluation).

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python tools/gpu_cap.py --gb 30 rl_env/train/sample.py \
        --model qwen3-1.7b --set calibration --levels L0,L1 --samples 8 --out rl_env/calibration/qwen3-1.7b.jsonl
    (add --adapter DIR for a trained LoRA adapter, --greedy for one extra greedy sample per variant)

Generation: vLLM, in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0, so the gpu_cap cap covers it), temperature 1.0,
top_p 1.0, up to --max-tokens new tokens, one fixed sampling seed per (variant, level). Scoring: the last fenced
Python block of each completion runs in its own sandbox container (sandbox/runner.py) and verifier_core scores its
output with the variant's hidden seed (and the paper-protocol prompts for the paper variants), exactly as in training.
Writes one JSON line per completion and prints, per level: mean reward, share at 1.0, share with a program, and the
learnable share (variants whose samples are not all equal: GRPO gets a gradient only there).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RL_ENV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL_ENV / "train"), str(RL_ENV / "sandbox"), str(RL_ENV / "validation")]
from models import MODELS, chat_prompt, load_rows, local_path  # noqa: E402
from runner import VERIFIER_SHA256, SandboxRunner, extract_program  # noqa: E402
from validate_sandbox import extra_prompts  # noqa: E402


def select(rows, which):
    if which == "calibration":
        return [r for r in rows if r["calibration"]]
    if which == "heldout":
        return [r for r in rows if r["split"] == "heldout"]
    if which == "paper":
        return [r for r in rows if r["id"].startswith("paper-")]
    if which.startswith("train-first-"):
        return [r for r in rows if r["split"] == "train"][:int(which.rsplit("-", 1)[1])]
    by_id = {r["id"]: r for r in rows}
    return [by_id[i] for i in which.split(",")]


def seed_of(vid, level):
    return int.from_bytes(hashlib.sha256(f"{vid}/{level}".encode()).digest()[:4], "little")


def summarize(lines, label=""):
    by_v = defaultdict(list)
    for x in lines:
        if not x["greedy"]:
            by_v[x["variant"]].append(x["reward"])
    rewards = [r for rs in by_v.values() for r in rs]
    learnable = np.mean([len(set(rs)) > 1 for rs in by_v.values()])
    has_prog = np.mean([x["has_program"] for x in lines if not x["greedy"]])
    full = np.mean([r == 1.0 for r in rewards])
    nonzero = np.mean([r > 0 for r in rewards])
    print(f"{label}: {len(by_v)} variants x {len(rewards) // max(1, len(by_v))} samples; mean reward "
          f"{np.mean(rewards):.4f}; at 1.0 {full:.3f}; > 0 {nonzero:.3f}; with a program {has_prog:.3f}; "
          f"learnable share {learnable:.3f}", flush=True)
    return dict(variants=len(by_v), mean_reward=float(np.mean(rewards)), share_full=float(full),
                share_nonzero=float(nonzero), share_program=float(has_prog), learnable_share=float(learnable))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--set", default="calibration")
    ap.add_argument("--levels", default="L0,L1")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "run vLLM in this process (see the docstring)"

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    path = local_path(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    rows = select(load_rows(), args.set)
    levels = args.levels.split(",")
    reqs = []
    for level in levels:
        for r in rows:
            prompt = chat_prompt(tok, args.model, r["spec"], level, paper_prompts=r["id"].startswith("paper-"))
            reqs.append((r, level, prompt))
    longest = max(len(tok(p).input_ids) for _, _, p in reqs)
    t0 = time.time()
    llm = LLM(model=str(path), tokenizer=str(path), dtype="bfloat16", seed=0,
              gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=longest + args.max_tokens + 16,
              enable_lora=bool(args.adapter), max_lora_rank=32, enable_prefix_caching=True)
    load_s = time.time() - t0
    lora = LoRARequest("trained", 1, args.adapter) if args.adapter else None
    params = [SamplingParams(n=args.samples, temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens,
                             seed=seed_of(r["id"], level)) for r, level, _ in reqs]
    t1 = time.time()
    outs = llm.generate([p for _, _, p in reqs], params, lora_request=lora, use_tqdm=False)
    gen_s = time.time() - t1
    greedy = None
    if args.greedy:
        gp = SamplingParams(n=1, temperature=0.0, max_tokens=args.max_tokens)
        greedy = llm.generate([p for _, _, p in reqs], gp, lora_request=lora, use_tqdm=False)
    n_tokens = sum(len(c.token_ids) for o in outs for c in o.outputs)
    print(f"model {args.model} ({MODELS[args.model]['revision'][:12]}){' + adapter' if args.adapter else ''}: "
          f"load {load_s:.0f} s; {len(reqs)} prompts (longest {longest} tokens) x {args.samples} samples in "
          f"{gen_s:.0f} s, {n_tokens} new tokens ({n_tokens / gen_s:.0f} tokens/s)", flush=True)

    items = []
    for (r, level, _), o in zip(reqs, outs):
        for i, c in enumerate(o.outputs):
            items.append((r, level, i, False, c.text, len(c.token_ids), c.finish_reason))
    if greedy:
        for (r, level, _), o in zip(reqs, greedy):
            c = o.outputs[0]
            items.append((r, level, -1, True, c.text, len(c.token_ids), c.finish_reason))
    t2 = time.time()
    jobs = [(extract_program(text), r["spec"], r["seed"], extra_prompts(r)) for r, _, _, _, text, _, _ in items]
    results = SandboxRunner(workers=args.workers).score_many(jobs)
    score_s = time.time() - t2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with out.open("w") as f:
        for (r, level, i, is_greedy, text, ntok, finish), (prog, *_), res in zip(items, jobs, results):
            run = res.get("run") or {}
            x = dict(model=args.model, adapter=bool(args.adapter), variant=r["id"], split=r["split"],
                     algorithm=r["spec"]["algorithm"], level=level, sample=i, greedy=is_greedy,
                     reward=res["reward"], valid=res["valid"], error_message=res["error_message"],
                     blocks={b: v["error"] for b, v in (res.get("blocks") or {}).items()},
                     has_program=prog is not None, tokens=ntok, finish=finish, exit=run.get("exit"),
                     seconds=run.get("seconds"), timed_out=run.get("timed_out"), completion=text)
            f.write(json.dumps(x) + "\n")
            lines.append(x)
    print(f"scored {len(items)} completions in {score_s:.0f} s ({args.workers} sandbox workers); "
          f"verifier_core {VERIFIER_SHA256[:16]}; wrote {out}", flush=True)
    summary = {"model": args.model, "revision": MODELS[args.model]["revision"], "adapter": args.adapter,
               "set": args.set, "samples": args.samples, "temperature": args.temperature,
               "max_tokens": args.max_tokens, "load_s": load_s, "generate_s": gen_s, "new_tokens": n_tokens,
               "score_s": score_s, "verifier_core_sha256": VERIFIER_SHA256, "levels": {}}
    for level in levels:
        summary["levels"][level] = summarize([x for x in lines if x["level"] == level], f"{args.model} {level}")
        if greedy:
            g = [x["reward"] for x in lines if x["level"] == level and x["greedy"]]
            summary["levels"][level]["greedy_mean_reward"] = float(np.mean(g))
            print(f"  greedy mean reward {np.mean(g):.4f}")
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
