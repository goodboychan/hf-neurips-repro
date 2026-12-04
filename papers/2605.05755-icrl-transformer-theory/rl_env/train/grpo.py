"""GRPO post-training (TRL + LoRA) of a base model on the construction environment's training variants.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python tools/gpu_cap.py --gb 40 rl_env/train/grpo.py \
        --model qwen3-1.7b --level L0 --out local/rlenv-train/<run> [--max-steps 200]

Data: the 1,024 training variants (variants.jsonl, split "train"; never a held-out one), each as one prompt: the
instruction in GRPO mode at --level through the model's chat template (train/models.py), in a fixed shuffled order.
Reward: the environment's verifier, nothing else. The last fenced Python block of each completion runs in its own
sandbox container (sandbox/runner.py) and verifier_core.score_bytes scores the output with the variant's hidden
seed; no format bonus. Every rollout (step, variant, completion, reward, block errors) goes to rollouts.jsonl for
the audit. Generation: vLLM in colocate mode, in this process (so the gpu_cap cap covers it).
Settings (design.md section 6; fixed in the pre-registered plan): 8 prompts x 8 completions per step, temperature
1.0, completions up to 1,024 tokens, KL coefficient 0, learning rate 2e-5 after 10 warm-up steps (then constant),
LoRA r = 32, alpha = 64 on all linear layers, a checkpoint (adapter and optimizer state) every 25 steps;
--resume continues from the last one after a crash.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RL_ENV / "train"), str(RL_ENV / "sandbox")]
from models import MODELS, chat_prompt, load_rows, local_path  # noqa: E402
from runner import VERIFIER_SHA256, SandboxRunner, extract_program  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--level", required=True, choices=("L0", "L1"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=8, help="completions per forward/backward pass")
    ap.add_argument("--max-completion", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--vllm-memory", type=float, default=0.15)
    ap.add_argument("--vllm-max-len", type=int, default=3328, help="prompt (longest 2,149 tokens) + completion")
    ap.add_argument("--sleep-mode", action="store_true", help="vLLM sleep mode between generations")
    ap.add_argument("--sandbox-workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in --out")
    args = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "run vLLM in this process (see the docstring)"
    for k, v in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"), ("MASTER_ADDR", "127.0.0.1"),
                 ("MASTER_PORT", "29517")):
        os.environ.setdefault(k, v)   # single-process torch.distributed for vLLM's colocate mode

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = local_path(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    rows = [r for r in load_rows() if r["split"] == "train"]
    assert len(rows) == 1024 and not any(r["id"].startswith(("h", "paper")) for r in rows)
    by_id = {r["id"]: r for r in rows}
    order = list(rows)
    random.Random(args.seed).shuffle(order)
    data = Dataset.from_list([{"prompt": chat_prompt(tok, args.model, r["spec"], args.level), "variant": r["id"]}
                              for r in order])

    runner = SandboxRunner(workers=args.sandbox_workers)
    log = (out / "rollouts.jsonl").open("a")
    trainer = None   # set below; the reward function reads its step

    def verifier_reward(prompts, completions, variant, **_):
        jobs = [(extract_program(c), by_id[v]["spec"], by_id[v]["seed"], None) for c, v in zip(completions, variant)]
        t0 = time.time()
        results = runner.score_many(jobs)
        dt = time.time() - t0
        rewards = [float(r["reward"]) for r in results]
        for c, v, (prog, *_), r in zip(completions, variant, jobs, results):
            run = r.get("run") or {}
            log.write(json.dumps(dict(step=trainer.state.global_step, variant=v, reward=r["reward"], valid=r["valid"],
                                      has_program=prog is not None, error_message=r["error_message"],
                                      blocks={b: e["error"] for b, e in (r.get("blocks") or {}).items()},
                                      exit=run.get("exit"), seconds=run.get("seconds"), completion=c)) + "\n")
        log.flush()
        print(f"[reward] step {trainer.state.global_step}: {len(rewards)} rollouts scored in {dt:.1f} s, mean "
              f"{sum(rewards) / len(rewards):.4f}", flush=True)
        return rewards

    config = GRPOConfig(
        output_dir=str(out), seed=args.seed, max_steps=args.max_steps, learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup", warmup_steps=args.warmup,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.prompts_per_step * args.generations // args.micro_batch,
        num_generations=args.generations, max_completion_length=args.max_completion, temperature=1.0, top_p=1.0,
        beta=0.0, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_memory,
        vllm_max_model_length=args.vllm_max_len, vllm_enable_sleep_mode=args.sleep_mode,
        bf16=True, gradient_checkpointing=True, logging_steps=1, save_strategy="steps", save_steps=args.save_steps,
        save_only_model=False, report_to="none", log_completions=False, shuffle_dataset=False,
    )
    model = AutoModelForCausalLM.from_pretrained(path, dtype="bfloat16")
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[verifier_reward], args=config,
                          train_dataset=data, peft_config=lora)
    (out / "run_config.json").write_text(json.dumps(
        {"model": args.model, "repo": MODELS[args.model]["repo"], "revision": MODELS[args.model]["revision"],
         "level": args.level, "verifier_core_sha256": VERIFIER_SHA256, "args": vars(args),
         "grpo_config": {k: v for k, v in config.to_dict().items() if isinstance(v, (int, float, str, bool))}},
        indent=1, default=str) + "\n")
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    trainer.save_model(str(out / "final"))
    print(f"trained {args.max_steps} steps in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
